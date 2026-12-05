// MedNexus front-end helpers: dismiss flash messages after a few seconds.
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll(".flash").forEach(function (el) {
    setTimeout(function () {
      el.style.transition = "opacity 0.6s";
      el.style.opacity = "0";
      setTimeout(function () { el.remove(); }, 650);
    }, 5000);
  });
});
