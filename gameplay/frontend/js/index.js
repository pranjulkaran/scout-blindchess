let currentAuthMode = "login";

function setAuthMode(mode) {
    currentAuthMode = mode === "register" ? "register" : "login";
    const isReg = currentAuthMode === "register";

    document.getElementById("tab-login").classList.toggle("active", !isReg);
    document.getElementById("tab-login").setAttribute("aria-selected", String(!isReg));
    document.getElementById("tab-register").classList.toggle("active", isReg);
    document.getElementById("tab-register").setAttribute("aria-selected", String(isReg));

    document.getElementById("auth-submit-btn").textContent = isReg ? "Create Account" : "Sign In";
    document.getElementById("auth-pass").setAttribute("autocomplete", isReg ? "new-password" : "current-password");
    clearError();
}

function showError(msg) {
    const el = document.getElementById("auth-error");
    el.textContent = msg;
    el.hidden = false;
}

function clearError() {
    const el = document.getElementById("auth-error");
    el.textContent = "";
    el.hidden = true;
}

function setLoading(loading) {
    document.getElementById("auth-submit-btn").disabled = loading;
    document.getElementById("guest-btn").disabled = loading;
}

async function checkSession() {
    const token = localStorage.getItem("pomdp_token");
    if (!token) return;
    try {
        const res = await fetch(`/api/auth/me?token=${encodeURIComponent(token)}`);
        if (res.ok) {
            window.location.href = "/lobby";
        } else if (res.status === 401) {
            localStorage.removeItem("pomdp_token");
            localStorage.removeItem("pomdp_username");
        }
    } catch (_) {
        // Stay on login page if offline
    }
}

async function submitAuth(type) {
    clearError();
    const user = document.getElementById("auth-user").value.trim();
    const pass = document.getElementById("auth-pass").value;

    if (type !== "guest") {
        if (user.length < 3) {
            showError("Username must be at least 3 characters.");
            return;
        }
        if (pass.trim().length < 6) {
            showError("Password must be at least 6 characters.");
            return;
        }
    }

    setLoading(true);
    try {
        const res = type === "guest"
            ? await fetch("/api/auth/guest", { method: "POST" })
            : await fetch(`/api/auth/${type}`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ username: user, password: pass }),
            });

        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            showError(data.detail || "Authentication failed. Please try again.");
            setLoading(false);
            return;
        }

        localStorage.setItem("pomdp_token", data.token);
        localStorage.setItem("pomdp_username", data.username);
        window.location.href = "/lobby";
    } catch (_) {
        showError("Unable to reach server. Please check your connection.");
        setLoading(false);
    }
}

window.onload = checkSession;