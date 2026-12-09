// Light / dark / system theme. Runs in <head> so the page never flashes the wrong theme.
(function () {
  var KEY = "nw-theme";
  var order = ["auto", "light", "dark"];
  var current = "auto";
  try { current = localStorage.getItem(KEY) || "auto"; } catch (e) { /* storage blocked */ }
  if (order.indexOf(current) < 0) current = "auto";

  function apply() {
    document.documentElement.setAttribute("data-theme", current);
    var buttons = document.querySelectorAll("[data-theme-toggle]");
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].textContent = "Theme: " + (current === "auto" ? "system" : current);
    }
  }
  apply();
  document.addEventListener("DOMContentLoaded", function () {
    apply();
    document.addEventListener("click", function (ev) {
      if (!ev.target.closest("[data-theme-toggle]")) return;
      current = order[(order.indexOf(current) + 1) % order.length];
      try { localStorage.setItem(KEY, current); } catch (e) { /* still switches for this page */ }
      apply();
    });
  });
})();
