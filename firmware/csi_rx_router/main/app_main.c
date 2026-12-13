/*
 * NeuraWave CSI receiver, router mode (single-board setup).
 *
 * The board joins a Wi-Fi network, pings the gateway (router or laptop hotspot)
 * at NW_PING_HZ and captures CSI from the replies. Each CSI packet is sent over
 * console link (USB Serial/JTAG or UART0) as a binary frame (shared/frame_spec.md). This is the interim setup until
 * the dedicated transmitter/receiver pair (SRS 1.6.2) is built.
 *
 * Based on espressif/esp-csi examples/get-started/csi_recv_router (Apache-2.0).
 */
#include <string.h>

#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "ping/ping_sock.h"

#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
#include "driver/usb_serial_jtag.h"
#include "esp_vfs_dev.h"
#else
#include "driver/uart.h"
#include "esp_vfs_dev.h"
#endif

#include "nw_frame.h"

static const char *TAG = "nw_rx";

#define CONNECTED_BIT BIT0
#define FRAME_QUEUE_LEN 32
#define STAT_PERIOD_MS 5000
#define LINK_TX_BUFFER 16384

/*
 * Frames go out on the console link: the built-in USB Serial/JTAG port on chips
 * that have one (ESP32-S3, C3, C6), UART0 behind a USB bridge chip otherwise.
 * Console logs are routed through the same driver so frames and log lines are
 * each written whole and never interleave inside a frame.
 */
static void link_init(void)
{
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    cfg.tx_buffer_size = LINK_TX_BUFFER;
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&cfg));
    esp_vfs_usb_serial_jtag_use_driver();
#else
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 1024, LINK_TX_BUFFER, 0, NULL, 0));
    esp_vfs_dev_uart_use_driver(UART_NUM_0);
#endif
}

static void link_write(const uint8_t *data, size_t len)
{
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
    /* Bounded wait: if no host is reading, drop instead of stalling. */
    usb_serial_jtag_write_bytes(data, len, pdMS_TO_TICKS(20));
#else
    uart_write_bytes(UART_NUM_0, data, len);
#endif
}

typedef struct {
    uint16_t len;
    uint8_t data[NW_FRAME_MAX_SIZE];
} nw_out_frame_t;

static EventGroupHandle_t s_wifi_events;
static QueueHandle_t s_frame_queue;
static wifi_ap_record_t s_ap_info;
static uint32_t s_seq;
static volatile uint32_t s_dropped;

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(s_wifi_events, CONNECTED_BIT);
        ESP_LOGW(TAG, "Wi-Fi disconnected, retrying");
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)data;
        ESP_LOGW(TAG, "got ip " IPSTR " gw " IPSTR, IP2STR(&event->ip_info.ip),
                 IP2STR(&event->ip_info.gw));
        xEventGroupSetBits(s_wifi_events, CONNECTED_BIT);
    }
}

static void wifi_connect(void)
{
    s_wifi_events = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init_cfg));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event_handler, NULL));

    wifi_config_t sta_cfg = {0};
    strlcpy((char *)sta_cfg.sta.ssid, CONFIG_NW_WIFI_SSID, sizeof(sta_cfg.sta.ssid));
    strlcpy((char *)sta_cfg.sta.password, CONFIG_NW_WIFI_PASSWORD, sizeof(sta_cfg.sta.password));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());
    /* Power save would make the radio sleep between beacons and drop CSI. */
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    ESP_LOGW(TAG, "connecting to \"%s\"", CONFIG_NW_WIFI_SSID);
    xEventGroupWaitBits(s_wifi_events, CONNECTED_BIT, pdFALSE, pdTRUE, portMAX_DELAY);
}

/* Runs in the Wi-Fi task: encode and queue only, never block. */
static void csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    static nw_out_frame_t out;

    if (!info || !info->buf || memcmp(info->mac, ctx, 6) != 0) {
        return;
    }

    const wifi_pkt_rx_ctrl_t *rx = &info->rx_ctrl;
    nw_frame_hdr_t hdr = {
        .node_id = CONFIG_NW_NODE_ID,
        .seq = s_seq++,
        .timestamp_us = rx->timestamp,
        .rssi = rx->rssi,
        .noise_floor = rx->noise_floor,
        .channel = rx->channel,
        .flags = (info->first_word_invalid ? NW_FLAG_FIRST_WORD_INVALID : 0) |
                 (rx->sig_mode ? NW_FLAG_HT : 0) | (rx->cwb ? NW_FLAG_HT40 : 0),
        .rate = rx->rate,
    };
    uint16_t iq_len = info->len > NW_FRAME_MAX_IQ ? NW_FRAME_MAX_IQ : info->len;
    out.len = (uint16_t)nw_frame_encode(out.data, sizeof(out.data), &hdr, info->buf, iq_len);
    if (out.len == 0 || xQueueSend(s_frame_queue, &out, 0) != pdTRUE) {
        s_dropped++;
    }
}

static void uart_writer_task(void *arg)
{
    static nw_out_frame_t frame;
    for (;;) {
        if (xQueueReceive(s_frame_queue, &frame, portMAX_DELAY) == pdTRUE) {
            link_write(frame.data, frame.len);
        }
    }
}

static void stats_task(void *arg)
{
    uint32_t last_seq = 0;
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(STAT_PERIOD_MS));
        uint32_t seq = s_seq;
        ESP_LOGW(TAG, "stat csi_hz=%lu dropped=%lu",
                 (unsigned long)((seq - last_seq) * 1000 / STAT_PERIOD_MS),
                 (unsigned long)s_dropped);
        last_seq = seq;
    }
}

static void csi_init(void)
{
    /* LLTF only, as in the esp-csi router example: every router sends it. */
    wifi_csi_config_t csi_cfg = {
        .lltf_en = true,
        .htltf_en = false,
        .stbc_htltf2_en = false,
        .ltf_merge_en = true,
        .channel_filter_en = false,
        /* Fixed scaling, so amplitude does not depend on automatic gain.
         * shift is a left shift: 2 puts typical amplitudes near 25 of 127.
         * Keep it identical across all recordings. */
        .manu_scale = true,
        .shift = 2,
    };
    ESP_ERROR_CHECK(esp_wifi_sta_get_ap_info(&s_ap_info));
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(csi_rx_cb, s_ap_info.bssid));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
    ESP_LOGW(TAG, "CSI on, channel %d, rssi %d", s_ap_info.primary, s_ap_info.rssi);
}

static void ping_gateway_start(void)
{
    esp_netif_ip_info_t ip;
    esp_netif_get_ip_info(esp_netif_get_handle_from_ifkey("WIFI_STA_DEF"), &ip);

    esp_ping_config_t cfg = ESP_PING_DEFAULT_CONFIG();
    cfg.count = 0; /* forever */
    cfg.interval_ms = 1000 / CONFIG_NW_PING_HZ;
    /* Do not wait for each reply: a busy router answers late, and a late
     * reply still gives CSI. Without this the rate drops to 1/RTT. */
    cfg.timeout_ms = cfg.interval_ms;
    cfg.data_size = 1;
    cfg.task_stack_size = 3072;
    cfg.target_addr.u_addr.ip4.addr = ip4_addr_get_u32(&ip.gw);
    cfg.target_addr.type = ESP_IPADDR_TYPE_V4;

    esp_ping_callbacks_t cbs = {0};
    esp_ping_handle_t ping;
    ESP_ERROR_CHECK(esp_ping_new_session(&cfg, &cbs, &ping));
    ESP_ERROR_CHECK(esp_ping_start(ping));
    ESP_LOGW(TAG, "pinging gateway at %d Hz", CONFIG_NW_PING_HZ);
}

void app_main(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    link_init();
    esp_log_level_set("*", ESP_LOG_WARN);

    s_frame_queue = xQueueCreate(FRAME_QUEUE_LEN, sizeof(nw_out_frame_t));
    xTaskCreate(uart_writer_task, "nw_uart", 4096, NULL, 5, NULL);

    wifi_connect();
    csi_init();
    ping_gateway_start();
    xTaskCreate(stats_task, "nw_stat", 3072, NULL, 1, NULL);
}
