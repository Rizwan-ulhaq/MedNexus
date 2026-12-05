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

// Show/hide password toggle on the sign-in form. The icon swap is driven by
// the aria-pressed state in the stylesheet; this only flips the input type
// and keeps the accessible label in sync.
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll(".password-toggle").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var field = btn.closest(".password-field");
      if (!field) { return; }
      var input = field.querySelector("input");
      if (!input) { return; }
      var show = input.type === "password";
      input.type = show ? "text" : "password";
      btn.setAttribute("aria-pressed", show ? "true" : "false");
      btn.setAttribute("aria-label", show ? "Hide password" : "Show password");
    });
  });
});
