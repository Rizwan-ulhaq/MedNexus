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

// Chat thread auto-refresh: on a chat thread page only, reload every
// 15 seconds so new messages appear without a manual reload. A reload is
// skipped while the user has text in the message box, so typing is never
// lost mid-message.
document.addEventListener("DOMContentLoaded", function () {
  if (!document.querySelector("[data-chat-thread]")) { return; }
  setInterval(function () {
    var box = document.getElementById("chat-body");
    if (box && box.value.trim() !== "") { return; }
    window.location.reload();
  }, 15000);
});

// Save-to-record forms: when a patient is chosen, the appointment picker
// only offers that patient's own appointments.
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll("[data-save-form]").forEach(function (form) {
    var patientSel = form.querySelector("[data-patient-select]");
    var apptSel = form.querySelector("[data-appointment-select]");
    if (!patientSel || !apptSel) { return; }
    function filter() {
      var pid = patientSel.value;
      apptSel.querySelectorAll("option[data-patient]").forEach(function (opt) {
        opt.hidden = pid !== "" && opt.getAttribute("data-patient") !== pid;
      });
      var selected = apptSel.selectedOptions[0];
      if (selected && selected.hidden) { apptSel.value = ""; }
    }
    patientSel.addEventListener("change", filter);
    filter();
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

// Sidebar toggle: on wide screens it collapses the sidebar away and the
// choice is remembered across pages; on narrow screens it opens and
// closes the sidebar panel instead.
document.addEventListener("DOMContentLoaded", function () {
  var btn = document.getElementById("sidebarToggle");
  var bar = document.getElementById("sidebar");
  if (!btn || !bar) { return; }
  if (window.localStorage.getItem("mednexus-sidebar") === "collapsed") {
    document.body.classList.add("sidebar-collapsed");
    btn.setAttribute("aria-expanded", "false");
  }
  btn.addEventListener("click", function () {
    if (window.innerWidth <= 860) {
      var open = bar.classList.toggle("open");
      btn.setAttribute("aria-expanded", open ? "true" : "false");
    } else {
      var collapsed = document.body.classList.toggle("sidebar-collapsed");
      window.localStorage.setItem("mednexus-sidebar",
                                   collapsed ? "collapsed" : "open");
      btn.setAttribute("aria-expanded", collapsed ? "false" : "true");
    }
  });
});

// Destructive forms (record deletion) carry a data-confirm message; ask
// before submitting so a stray click cannot remove a record.
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll("form[data-confirm]").forEach(function (form) {
    form.addEventListener("submit", function (ev) {
      if (!window.confirm(form.getAttribute("data-confirm"))) {
        ev.preventDefault();
      }
    });
  });
});
