// Washroom Overview: keeps every slot live from /api/stream (Server-Sent Events).
// The server decides each room's status (including Offline and Prolonged on its
// own timer); this script only draws it and runs the clocks between updates.
(function () {
  "use strict";

  var slotsEl = document.querySelector(".slots");
  var connEl = document.querySelector(".conn");
  var connText = document.querySelector(".conn-text");
  var rooms = {};
  var clockOffset = 0; // server clock minus browser clock, seconds

  function serverNow() { return Date.now() / 1000 + clockOffset; }

  function fmtDuration(s) {
    s = Math.max(0, Math.floor(s));
    var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    var mm = (h ? String(m).padStart(2, "0") : String(m)), ss = String(sec).padStart(2, "0");
    return h ? h + ":" + mm + ":" + ss : mm + ":" + ss;
  }

  function fmtAgo(s) {
    s = Math.max(0, Math.round(s));
    if (s < 90) return s + " s";
    if (s < 5400) return Math.round(s / 60) + " min";
    return Math.round(s / 3600) + " h";
  }

  function slotFor(room) {
    var el = slotsEl.querySelector('[data-room="' + CSS.escape(room.id) + '"]');
    if (el) return el;
    // A room added after the page loaded: build its slot.
    el = document.createElement("article");
    el.className = "slot";
    el.setAttribute("data-room", room.id);
    el.innerHTML = '<h2 class="slot-name"></h2><div class="slot-state">' +
      '<svg class="slot-icon" aria-hidden="true"><use></use></svg><span class="slot-label"></span></div>' +
      '<p class="slot-timer"></p><p class="slot-detail"></p>';
    slotsEl.appendChild(el);
    return el;
  }

  function draw(room) {
    var el = slotFor(room);
    el.setAttribute("data-status", room.status);
    el.querySelector(".slot-name").textContent = room.name;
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

  function apply(snap) {
    clockOffset = snap.server_now - Date.now() / 1000;
    var seen = {};
    snap.rooms.forEach(function (room) {
      rooms[room.id] = room;
      seen[room.id] = true;
      draw(room);
    });
    Object.keys(rooms).forEach(function (id) {
      if (!seen[id]) {
        delete rooms[id];
        var el = slotsEl.querySelector('[data-room="' + CSS.escape(id) + '"]');
        if (el) el.remove();
      }
    });
  }

  function setConn(state, text) {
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
      var el = slotsEl.querySelector('[data-room="' + CSS.escape(id) + '"]');
      if (el) tick(rooms[id], el);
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
      if (r.status === 401) window.location.href = "/login?next=/";
    }).catch(function () { /* server down: keep retrying */ });
  };
})();
