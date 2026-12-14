// Default settings, shared by background.js (importScripts) and popup.html.
// Saved values live in chrome.storage.local under the same keys.
const POD_DEFAULTS = {
  // The POD Extractor web app (scripts/start_studio.sh serves it on port 8100).
  webAppUrl: "http://127.0.0.1:8100",
  // Always on: tabs open by themselves when images are waiting. Only the
  // popup's Pause sets this to false; a browser restart, an extension
  // reload or a new batch on the web app turns it back on.
  running: true,
  // ChatGPT tabs: always ONE (see POD_MAX_CHATGPT_TABS). Parallel tabs on
  // one ChatGPT Plus account rushed the extractions and hit rate limits.
  tabCount: 1,
  // Gemini QA tabs (grading finished designs) at most; 0 = no QA.
  qaTabCount: 2,
  // Gemini QA tabs in their own small window (true) or next to the web app
  // tab (false). A tab hidden behind the web app tab does not render Gemini's
  // answer (it stops at '{ "score":'), the previews or the sent message.
  qaSeparateWindow: true,
  // When the queue is empty: close every worker tab (true) or keep one (false).
  autoCloseTabs: false,
  // Sent to ChatGPT for every job. Empty = use the prompt the web app sends
  // (with the chroma-key background picked for each photo). A custom prompt
  // always gets the job's background rule appended.
  prompt: "",
};

// Hard limit of ChatGPT tabs working at once, whatever was saved before.
const POD_MAX_CHATGPT_TABS = 1;

// Earlier default prompts: a saved prompt equal to one of these was never
// edited by the user, so it is upgraded to the current default.
const POD_OLD_DEFAULT_PROMPTS = [
  "Extract ONLY the exact graphic illustration and typography printed on the t-shirt in this photo. " +
    "Keep 100% of the original artwork details, colors, proportions, and text completely faithful to " +
    "the original design without redesigning or altering anything. Flatten all fabric wrinkles and " +
    "perspective distortion into a clean, straight 2D vector-style graphic centered on a pure solid " +
    "white (#FFFFFF) background. Remove the t-shirt, sleeves, collar, and wooden/background surface completely.",
  "Extract only the flat 2D graphic design from this apparel, remove all fabric folds, " +
    "wrinkles, and perspective distortion, output on a solid pure white background, " +
    "crisp edges, high resolution",
];

// Earlier default web app URLs (the Studio moved from port 8000 to 8100 so
// it can run next to another app on 8000). A saved URL equal to one of these
// was never edited by the user, so it is upgraded to the current default.
const POD_OLD_DEFAULT_WEBAPP_URLS = ["http://127.0.0.1:8000", "http://localhost:8000"];
