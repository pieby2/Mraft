// MRAFT Frontend Configuration
// 1. Update HF_SPACE_URL to your Hugging Face Space URL (no trailing slash).
// 2. Optionally add SUPABASE_URL + SUPABASE_ANON_KEY so cached predictions
//    load in <100ms directly from Supabase even when the HF Space is asleep!
(function () {
    const HF_SPACE_URL = "https://YOUR-USERNAME-YOUR-SPACE.hf.space";
    const SUPABASE_URL = "https://vudsyuiymjtgfrouiddw.supabase.co";
    const SUPABASE_ANON_KEY = "sb_publishable_WbjU8AS7x5sEywcv-DG_og_6rOpMUtI"; // public read-only key (safe in browser)

    const host = window.location.hostname;
    const isSameOriginHost =
        host === "localhost" ||
        host === "127.0.0.1" ||
        host.endsWith(".hf.space");

    window.MRAFT_CONFIG = {
        // When hosted on Vercel / Netlify / custom domain, call the HF Space for uncached requests.
        // When served from HF Space itself or localhost, use same-origin relative URLs.
        API_BASE_URL: isSameOriginHost ? "" : HF_SPACE_URL.replace(/\/+$/, ""),
        // Optional Supabase direct read-only config for instant cached predictions
        SUPABASE_URL: SUPABASE_URL.replace(/\/+$/, ""),
        SUPABASE_ANON_KEY,
        // Wake-up polling interval (ms) while the HF Space is starting / loading models
        WAKE_POLL_INTERVAL_MS: 3000,
        // Per-request timeout for health pings (ms)
        HEALTH_TIMEOUT_MS: 8000,
    };
})();
