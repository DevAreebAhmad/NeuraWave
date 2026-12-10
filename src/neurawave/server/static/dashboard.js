// Live room state from /api/stream (Server-Sent Events), shared by the
// Washroom Overview and the room detail page.
//
// The server decides each room's status (including Offline and Prolonged on its
// own timer); this script only draws it and runs the clocks between updates.
// - .slot[data-room] elements are kept in sync; on the overview
//   (.slots[data-auto-add]) slots for new rooms are added and removed ones dropped.
// - [data-room-fields="<id>"] [data-field] elements get room details (detail page).
// - every update fires a "nw:room" event on document with the room as detail.
(function () {
  "use strict";

  var slotsEl = document.querySelector(".slots");
  if (!slotsEl) return;
  var autoAdd = slotsEl.hasAttribute("data-auto-add");
  var tzName = document.documentElement.getAttribute("data-tz") || undefined;
  var connEl = document.querySelector(".conn");
  var connText = document.querySelector(".conn-text");
  var rooms = {};
  var clockOffset = 0; // server clock minus browser clock, seconds

  function serverNow() { return Date.now() / 1000 + clockOffset; }

  function fmtDuration(s) {
    s = Math.max(0, Math.floor(s));
    var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    var mm = h ? String(m).padStart(2, "0") : String(m);
    return (h ? h + ":" + mm : mm) + ":" + String(sec).padStart(2, "0");
  }

  function fmtAgo(s) {
    s = Math.max(0, Math.round(s));
    if (s < 90) return s + " s";
    if (s < 5400) return Math.round(s / 60) + " min";
    return Math.round(s / 3600) + " h";
  }

  var clockFmt;
  try {
    clockFmt = new Intl.DateTimeFormat("en-GB", { timeZone: tzName, hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch (e) {
    clockFmt = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }
  function fmtClock(ts) { return ts == null ? "" : clockFmt.format(new Date(ts * 1000)); }

  function findSlot(id) {
    return slotsEl.querySelector('.slot[data-room="' + CSS.escape(id) + '"]');
  }

  function slotFor(room) {
    var el = findSlot(room.id);
    if (el || !autoAdd) return el;
    el = document.createElement("article");
    el.className = "slot";
    el.setAttribute("data-room", room.id);
    el.innerHTML = '<h2 class="slot-name"><a></a></h2><div class="slot-state">' +
      '<svg class="slot-icon" aria-hidden="true"><use></use></svg><span class="slot-label"></span></div>' +
      '<p class="slot-timer"></p><p class="slot-detail"></p>';
    el.querySelector("a").setAttribute("href", "/rooms/" + encodeURIComponent(room.id));
    slotsEl.appendChild(el);
    return el;
  }

  function draw(room) {
    var el = slotFor(room);
    if (!el) return;
    el.setAttribute("data-status", room.status);
    var link = el.querySelector(".slot-name a");
    if (link) link.textContent = room.name; // the detail page keeps its own heading
    el.querySelector(".slot-label").textContent = room.label;
    el.querySelector(".slot-icon use").setAttribute("href", "#i-" + room.status);
    tick(room, el);
  }

  function tick(room, el) {
    var now = serverNow();
    var timer = "", detail = "";
    switch (room.status) {
      case "occupied":
        timer = room.since != null ? fmtDuration(now - room.since) : "";
        detail = room.confidence != null ? "Confidence " + Math.round(room.confidence * 100) + "%" : "";
        break;
      case "prolonged":
        timer = room.since != null ? fmtDuration(now - room.since) : "";
        detail = "Over the " + room.prolonged_minutes + " min limit";
        break;
      case "vacant":
        timer = room.since != null ? "for " + fmtDuration(now - room.since) : "";
        break;
      case "offline":
        if (room.receiver_online === false && room.health_received_at != null &&
            now - room.health_received_at <= 10) {
          detail = "Receiver disconnected";
        } else if (room.health_received_at != null) {
          detail = "No signal from gateway for " + fmtAgo(now - room.health_received_at);
        } else {
          detail = "No signal from gateway";
        }
        break;
      case "not_ready":
        detail = "Waiting for the room gateway";
        break;
    }
    el.querySelector(".slot-timer").textContent = timer;
    el.querySelector(".slot-detail").textContent = detail;
  }

  function fieldText(room, name) {
    var now = serverNow();
    switch (name) {
      case "since": return room.since != null ? fmtClock(room.since) : "";
      case "confidence": return room.confidence != null ? Math.round(room.confidence * 100) + "%" : "";
      case "model_id": return room.model_id || "";
      case "gateway_id": return room.gateway_id || "";
      case "receiver":
        if (room.receiver_online == null) return "";
        if (!room.receiver_online) return "Disconnected";
        // Gateway silent: the last "connected" report is stale, do not repeat it.
        return room.status === "offline" ? "Unknown, no recent report" : "Connected";
      case "packet_rate": return room.packet_rate != null ? room.packet_rate.toFixed(1) + " /s" : "";
      case "loss": return room.loss_ratio != null ? (room.loss_ratio * 100).toFixed(1) + "%" : "";
      case "rssi": return room.rssi != null ? room.rssi + " dBm" : "";
      case "channel": return room.channel != null ? String(room.channel) : "";
      case "last_seen":
        return room.health_received_at != null
          ? fmtAgo(now - room.health_received_at) + " ago (" + fmtClock(room.health_received_at) + ")" : "";
    }
    return null;
  }

  function drawFields(room) {
    var box = document.querySelector('[data-room-fields="' + CSS.escape(room.id) + '"]');
    if (!box) return;
    var els = box.querySelectorAll("[data-field]");
    for (var i = 0; i < els.length; i++) {
      var text = fieldText(room, els[i].getAttribute("data-field"));
      if (text !== null) els[i].textContent = text === "" ? "Not reported" : text;
    }
  }

  function apply(snap) {
    clockOffset = snap.server_now - Date.now() / 1000;
    var seen = {};
    snap.rooms.forEach(function (room) {
      var before = rooms[room.id];
      rooms[room.id] = room;
      seen[room.id] = true;
      draw(room);
      drawFields(room);
      document.dispatchEvent(new CustomEvent("nw:room", { detail: { room: room, before: before } }));
    });
    if (autoAdd) {
      Object.keys(rooms).forEach(function (id) {
        if (!seen[id]) {
          delete rooms[id];
          var el = findSlot(id);
          if (el) el.remove();
        }
      });
    }
  }

  function setConn(state, text) {
    if (!connEl) return;
    connEl.setAttribute("data-conn", state);
    connText.textContent = text;
    // Never let a dead connection leave old states looking current.
    slotsEl.classList.toggle("stale", state === "lost");
  }

  // First paint from the snapshot the server rendered into the page.
  try { apply(JSON.parse(document.getElementById("initial-snapshot").textContent)); }
  catch (e) { /* the stream fills the page */ }

  setInterval(function () {
    Object.keys(rooms).forEach(function (id) {
      var el = findSlot(id);
      if (el) tick(rooms[id], el);
      drawFields(rooms[id]);
    });
  }, 1000);

  var source = new EventSource("/api/stream");
  source.onopen = function () { setConn("live", "Live"); };
  source.onmessage = function (ev) {
    setConn("live", "Live");
    try { apply(JSON.parse(ev.data)); } catch (e) { /* ignore a malformed frame */ }
  };
  source.onerror = function () {
    setConn("lost", "Connection lost, states may be out of date. Reconnecting");
    // EventSource retries by itself; if the session expired, go to sign-in.
    fetch("/api/rooms", { credentials: "same-origin" }).then(function (r) {
      if (r.status === 401) window.location.href = "/login?next=" + encodeURIComponent(location.pathname);
    }).catch(function () { /* server down: keep retrying */ });
  };
})();
