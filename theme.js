const toggle = document.getElementById("themeToggle");
const icon = document.getElementById("themeIcon");

// Load saved theme
if (localStorage.getItem("theme") === "light") {
    document.body.classList.add("light");
    icon.textContent = "🌞";
}

toggle.addEventListener("click", () => {
    document.body.classList.toggle("light");

    if (document.body.classList.contains("light")) {
        localStorage.setItem("theme", "light");
        icon.textContent = "🌞";
    } else {
        localStorage.setItem("theme", "dark");
        icon.textContent = "🌙";
    }
});
