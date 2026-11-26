idf_component_register(SRCS "app_main.c"
                       INCLUDE_DIRS "."
                       PRIV_REQUIRES nw_frame esp_wifi esp_netif esp_event nvs_flash lwip driver vfs)
