document.addEventListener('DOMContentLoaded', () => {
    const chatForm = document.getElementById('chat-form');
    const userInput = document.getElementById('user-input');
    const chatHistory = document.getElementById('chat-history');
    const sendButton = document.getElementById('send-button');

    // Add user message to UI
    function addUserMessage(text) {
        const msgDiv = document.createElement('div');
        msgDiv.className = 'message user-message';
        msgDiv.innerHTML = `
            <div class="message-bubble">${text}</div>
        `;
        chatHistory.appendChild(msgDiv);
        scrollToBottom();
    }

    // Add system/agent message to UI (parsed with markdown)
    function addSystemMessage(markdownText) {
        const msgDiv = document.createElement('div');
        msgDiv.className = 'message system-message';
        // Parse markdown if marked is loaded
        const htmlContent = typeof marked !== 'undefined' ? marked.parse(markdownText) : markdownText;
        msgDiv.innerHTML = `
            <div class="message-bubble">
                <div class="agent-name">Support Agent</div>
                ${htmlContent}
            </div>
        `;
        chatHistory.appendChild(msgDiv);
        scrollToBottom();
    }

    // Show typing indicator
    function showTypingIndicator() {
        const indicator = document.createElement('div');
        indicator.className = 'typing-indicator';
        indicator.id = 'typing-indicator';
        indicator.innerHTML = `
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
        `;
        chatHistory.appendChild(indicator);
        scrollToBottom();
    }

    // Remove typing indicator
    function removeTypingIndicator() {
        const indicator = document.getElementById('typing-indicator');
        if (indicator) {
            indicator.remove();
        }
    }

    // Scroll to bottom of chat
    function scrollToBottom() {
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const query = userInput.value.trim();
        if (!query) return;

        // Display user message
        addUserMessage(query);
        userInput.value = '';
        sendButton.disabled = true;

        showTypingIndicator();

        try {
            const response = await fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ query })
            });

            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const data = await response.json();
            removeTypingIndicator();
            addSystemMessage(data.response);
        } catch (error) {
            removeTypingIndicator();
            addSystemMessage('Sorry, there was an error processing your request. Please try again later.');
            console.error('Chat error:', error);
        } finally {
            sendButton.disabled = false;
            userInput.focus();
        }
    });
});
