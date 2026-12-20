/**
 * script.js — Chatbot Frontend Logic
 *
 * Handles user input, sends requests to the FastAPI backend,
 * and displays responses in the chat window.
 */

// ──────────────────────────────────────────────
// Configuration
// ──────────────────────────────────────────────

/** Backend API base URL */
const API_URL = "http://localhost:8001";

// ──────────────────────────────────────────────
// DOM References
// ──────────────────────────────────────────────

const chatMessages = document.getElementById("chatMessages");
const userInput    = document.getElementById("userInput");
const sendBtn      = document.getElementById("sendBtn");

// ──────────────────────────────────────────────
// Helpers
// ──────────────────────────────────────────────

/**
 * Scroll the chat window to the bottom so the latest
 * message is visible.
 */
function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

/**
 * Create the small avatar icon used for bot messages.
 * Returns an HTML string.
 */
function botAvatarHTML() {
    return `
        <div class="message-avatar">
            <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18"
                 viewBox="0 0 24 24" fill="none" stroke="currentColor"
                 stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <rect x="3" y="11" width="18" height="10" rx="2"/>
                <circle cx="12" cy="5" r="3"/>
                <line x1="8" y1="16" x2="8" y2="16"/>
                <line x1="16" y1="16" x2="16" y2="16"/>
            </svg>
        </div>`;
}

// ──────────────────────────────────────────────
// Message Rendering
// ──────────────────────────────────────────────

/**
 * Append a user message bubble to the chat window.
 * @param {string} text — The user's message text.
 */
function addUserMessage(text) {
    const div = document.createElement("div");
    div.classList.add("message", "user-message");
    div.innerHTML = `<div class="message-content"><p>${escapeHTML(text)}</p></div>`;
    chatMessages.appendChild(div);
    scrollToBottom();
}

/**
 * Append a bot message bubble to the chat window.
 * @param {string} text — The bot's response text.
 */
function addBotMessage(text) {
    const div = document.createElement("div");
    div.classList.add("message", "bot-message");
    div.innerHTML = `${botAvatarHTML()}<div class="message-content"><p>${escapeHTML(text)}</p></div>`;
    chatMessages.appendChild(div);
    scrollToBottom();
}

/**
 * Show an animated typing indicator while waiting
 * for the backend response. Returns the DOM element
 * so it can be removed later.
 */
function showTypingIndicator() {
    const div = document.createElement("div");
    div.classList.add("typing-indicator");
    div.id = "typingIndicator";
    div.innerHTML = `
        ${botAvatarHTML()}
        <div class="typing-dots">
            <span></span><span></span><span></span>
        </div>`;
    chatMessages.appendChild(div);
    scrollToBottom();
    return div;
}

/**
 * Remove the typing indicator from the chat.
 */
function removeTypingIndicator() {
    const el = document.getElementById("typingIndicator");
    if (el) el.remove();
}

/**
 * Basic HTML-escape to prevent XSS when rendering
 * user or bot text into the DOM.
 */
function escapeHTML(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
}

// ──────────────────────────────────────────────
// API Communication
// ──────────────────────────────────────────────

/**
 * Send the user's question to the backend /chat endpoint
 * and return the bot's answer.
 * @param {string} question
 * @returns {Promise<string>}
 */
async function fetchAnswer(question) {
    const response = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
    });

    if (!response.ok) {
        throw new Error(`Server responded with status ${response.status}`);
    }

    const data = await response.json();
    return data.answer;
}

// ──────────────────────────────────────────────
// Main Send Handler
// ──────────────────────────────────────────────

/**
 * Handle the user pressing "Send" or hitting Enter.
 * 1. Display the user message.
 * 2. Show a typing indicator.
 * 3. Call the backend.
 * 4. Display the bot's answer (or an error).
 */
async function handleSend() {
    const text = userInput.value.trim();
    if (!text) return;  // Ignore empty input

    // Show user message and clear the input field
    addUserMessage(text);
    userInput.value = "";
    userInput.focus();

    // Disable the button while waiting
    sendBtn.disabled = true;

    // Show typing animation
    showTypingIndicator();

    try {
        const answer = await fetchAnswer(text);
        removeTypingIndicator();
        addBotMessage(answer);
    } catch (error) {
        removeTypingIndicator();
        addBotMessage("⚠️ Could not reach the server. Make sure the backend is running on http://localhost:8001.");
        console.error("Chat error:", error);
    } finally {
        sendBtn.disabled = false;
    }
}

// ──────────────────────────────────────────────
// Event Listeners
// ──────────────────────────────────────────────

// Click the Send button
sendBtn.addEventListener("click", handleSend);

// Press Enter to send (Shift+Enter does nothing special here)
userInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSend();
    }
});

// Auto-focus the input when the page loads
window.addEventListener("DOMContentLoaded", () => {
    userInput.focus();
});
