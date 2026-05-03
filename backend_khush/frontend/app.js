// PowerMind Web Dashboard Logic

document.addEventListener('DOMContentLoaded', () => {
    const chatForm = document.getElementById('chat-form');
    const queryInput = document.getElementById('query-input');
    const chatContainer = document.getElementById('chat-container');
    const dashboardContent = document.getElementById('dashboard-content');
    const sendBtn = document.getElementById('send-btn');

    // Generate a unique session ID for this browser tab
    let sessionId = 'web-' + Math.random().toString(36).substring(2, 10);

    // Render markdown options safely
    marked.setOptions({
        breaks: true,
        gfm: true
    });

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const question = queryInput.value.trim();
        if (!question) return;

        // 1. Add User Message to Chat
        appendMessage('user', question);
        queryInput.value = '';
        
        // Disable input while generating
        queryInput.disabled = true;
        sendBtn.disabled = true;

        // 2. Add typing indicator
        const typingId = addTypingIndicator();

        try {
            // 3. Call API
            const response = await fetch('/api/v1/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    question: question,
                    session_id: sessionId,
                    debug: true
                })
            });

            if (!response.ok) {
                throw new Error(`API Error: ${response.statusText}`);
            }

            const data = await response.json();

            // 4. Remove typing indicator and show AI response
            removeElement(typingId);
            appendMessage('ai', data.answer, data);

            // 5. Update Trust Dashboard
            updateDashboard(data);

        } catch (error) {
            console.error(error);
            removeElement(typingId);
            appendMessage('ai', `**Error:** Could not connect to the PowerMind server. Make sure it is running. (${error.message})`);
        } finally {
            queryInput.disabled = false;
            sendBtn.disabled = false;
            queryInput.focus();
        }
    });

    function appendMessage(sender, text, rawData = null) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${sender}-message`;
        
        const avatar = document.createElement('div');
        avatar.className = 'avatar';
        avatar.textContent = sender === 'user' ? 'U' : '⚡';

        const bubble = document.createElement('div');
        bubble.className = 'message-bubble';
        
        if (sender === 'ai') {
            let finalAnswer = text;
            let thought = "";
            
            // Extract <think> block
            const thinkMatch = finalAnswer.match(/<think>([\s\S]*?)<\/think>/i);
            if (thinkMatch) {
                thought = thinkMatch[1].trim();
                finalAnswer = finalAnswer.replace(thinkMatch[0], '').trim();
            }

            // Build page -> docId map
            let pageMap = {};
            if (rawData && rawData.evidence_snippets) {
                rawData.evidence_snippets.forEach(e => {
                    pageMap[e.page] = e.document_id;
                });
            }

            // Parse markdown
            let html = marked.parse(finalAnswer);

            // Replace [pX] with citation hovers
            html = html.replace(/\[p(\d+)(?::c\w+)?\]/g, (match, page) => {
                const docId = pageMap[page] || '';
                if (!docId) return match;
                const imgSrc = `/images/${docId}_p${page}_preview.png`;
                return `<span class="citation-hover" onmouseover="showPreview('${imgSrc}')" onmouseout="hidePreview()">[p${page}]</span>`;
            });

            // If we have thoughts, prepend them as a collapsible detail block
            if (thought) {
                const details = document.createElement('details');
                details.className = 'thought-box';
                const summary = document.createElement('summary');
                summary.textContent = 'Chain of Thought (Reasoning)';
                const content = document.createElement('div');
                content.className = 'thought-content';
                content.innerHTML = marked.parse(thought);
                
                details.appendChild(summary);
                details.appendChild(content);
                bubble.appendChild(details);
            }

            const answerDiv = document.createElement('div');
            answerDiv.innerHTML = html;
            bubble.appendChild(answerDiv);

        } else {
            bubble.textContent = text;
        }

        msgDiv.appendChild(avatar);
        msgDiv.appendChild(bubble);
        
        chatContainer.appendChild(msgDiv);
        scrollToBottom();
    }

    // Global Tooltip Logic
    window.showPreview = function(imgSrc) {
        let previewBox = document.getElementById('preview-tooltip');
        if (!previewBox) {
            previewBox = document.createElement('div');
            previewBox.id = 'preview-tooltip';
            document.body.appendChild(previewBox);
        }
        previewBox.innerHTML = `<img src="${imgSrc}" alt="Page Preview" style="width:100%; height:auto;">`;
        previewBox.style.display = 'block';
    };

    window.hidePreview = function() {
        const previewBox = document.getElementById('preview-tooltip');
        if (previewBox) {
            previewBox.style.display = 'none';
        }
    };
    
    document.addEventListener('mousemove', (e) => {
        const previewBox = document.getElementById('preview-tooltip');
        if (previewBox && previewBox.style.display === 'block') {
            previewBox.style.left = (e.pageX + 15) + 'px';
            previewBox.style.top = (e.pageY + 15) + 'px';
        }
    });

    function addTypingIndicator() {
        const id = 'typing-' + Date.now();
        const msgDiv = document.createElement('div');
        msgDiv.className = 'message ai-message';
        msgDiv.id = id;
        
        const avatar = document.createElement('div');
        avatar.className = 'avatar';
        avatar.textContent = '⚡';

        const bubble = document.createElement('div');
        bubble.className = 'message-bubble';
        
        const indicator = document.createElement('div');
        indicator.className = 'typing-indicator';
        indicator.innerHTML = '<div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>';
        
        bubble.appendChild(indicator);
        msgDiv.appendChild(avatar);
        msgDiv.appendChild(bubble);
        
        chatContainer.appendChild(msgDiv);
        scrollToBottom();
        
        return id;
    }

    function removeElement(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    function scrollToBottom() {
        chatContainer.scrollTop = chatContainer.scrollHeight;
    }

    function updateDashboard(data) {
        const level = data.confidence_level;
        const score = data.confidence_score.toFixed(4);
        const evidence = data.evidence_snippets || [];
        
        // NLI Status check (from debug info if available)
        let nliHtml = '';
        if (data.debug && data.debug.confidence && data.debug.confidence.explanation) {
            // Very simple check to see if NLI was mentioned in debug logs
            const isNliFailed = data.debug.confidence.explanation.includes('downgrade');
            if (isNliFailed) {
                nliHtml = `
                <div class="nli-status failed">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
                    NLI Contradiction Detected (Downgraded)
                </div>`;
            } else {
                nliHtml = `
                <div class="nli-status">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>
                    NLI Verification Passed
                </div>`;
            }
        }

        let evidenceHtml = '';
        if (evidence.length > 0) {
            evidenceHtml = evidence.map(e => `
                <div class="evidence-item">
                    <div class="evidence-meta">
                        <span>Page ${e.page}</span>
                        <span>Score: ${e.score ? e.score.toFixed(4) : 'N/A'}</span>
                    </div>
                    <div class="evidence-text">${e.text}</div>
                </div>
            `).join('');
        } else {
            evidenceHtml = '<p style="color: var(--text-muted); font-size: 0.85rem;">No evidence snippets returned.</p>';
        }

        dashboardContent.innerHTML = `
            ${nliHtml}
            <div class="card">
                <div class="card-title">Confidence Level</div>
                <div class="confidence-metric">
                    <span class="conf-level level-${level}">${level}</span>
                    <span class="conf-score">${score}</span>
                </div>
            </div>

            <div class="card" style="flex-grow: 1; display: flex; flex-direction: column;">
                <div class="card-title">Extracted Evidence</div>
                <div class="evidence-list" style="overflow-y: auto; flex-grow: 1; max-height: 400px;">
                    ${evidenceHtml}
                </div>
            </div>
        `;
    }
});
