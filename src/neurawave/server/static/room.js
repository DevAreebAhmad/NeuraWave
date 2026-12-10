// Room detail: refresh today's visits when the room becomes vacant (a visit just ended).
(function () {
  "use strict";
  var table = document.querySelector("[data-visits]");
  if (!table) return;
  var roomId = table.getAttribute("data-visits");
  var body = table.querySelector("tbody");
  var empty = document.querySelector("[data-visits-empty]");
  var count = document.querySelector("[data-visits-count]");

  function render(visits) {
    body.textContent = "";
    visits.forEach(function (v) {
      var tr = document.createElement("tr");
      [v.start, v.end, v.duration].forEach(function (text) {
        var td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
    table.hidden = visits.length === 0;
    if (empty) empty.hidden = visits.length !== 0;
    if (count) count.textContent = String(visits.length);
  }

  function refresh() {
    fetch("/api/rooms/" + encodeURIComponent(roomId) + "/visits/today", { credentials: "same-origin" })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (data) { if (data) render(data.visits); })
      .catch(function () { /* keep the current list */ });
  }

  document.addEventListener("nw:room", function (ev) {
    var room = ev.detail.room, before = ev.detail.before;
    if (room.id !== roomId || !before) return;
    if (before.occupancy === "occupied" && room.occupancy === "vacant") {
      setTimeout(refresh, 500); // visit_ended may arrive just after the state message
    }
  });
})();
