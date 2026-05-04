import React, { useEffect, useState, useCallback, useRef } from 'react';
import Navbar from './components/Navbar';
import Sidebar from './components/Sidebar';
import ChatInterface from './components/ChatInterface';
import AuthPage from './components/AuthPage';
import axios from 'axios';

// Attach JWT token to every axios request
axios.interceptors.request.use((config) => {
  const token = localStorage.getItem('token');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

const WELCOME_MSG = {
  id: 1, role: 'ai',
  content: 'Hello! I am ready to answer questions based on your uploaded documents. Ask me to compare data or show trends to see dynamic visualizations!',
};

function App() {
  // Auth state
  const [token, setToken] = useState(() => localStorage.getItem('token'));
  const [user, setUser] = useState(() => {
    try { return JSON.parse(localStorage.getItem('user')); } catch { return null; }
  });

  const handleLogin = (newToken, newUser) => {
    setToken(newToken);
    setUser(newUser);
  };

  const handleLogout = () => {
    localStorage.removeItem('token');
    localStorage.removeItem('user');
    localStorage.removeItem('chatSessionId');
    setToken(null);
    setUser(null);
  };

  // If not logged in, show auth page
  if (!token || !user) {
    return <AuthPage onLogin={handleLogin} />;
  }

  return <MainApp user={user} onLogout={handleLogout} />;
}

function MainApp({ user, onLogout }) {
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [activePdfPage, setActivePdfPage] = useState(0);
  const [searchQuery, setSearchQuery] = useState("");
  const [pdfViewKey, setPdfViewKey] = useState(0);
  const [messages, setMessages] = useState([WELCOME_MSG]);
  const [sessionId, setSessionId] = useState(() => localStorage.getItem('chatSessionId') || null);
  const [config, setConfig] = useState({ chunkSize: 512, topK: 5 });
  const [isTyping, setIsTyping] = useState(false);
  const [selectedModel, setSelectedModel] = useState('llama-3.3-70b-versatile');
  const [chatHistory, setChatHistory] = useState([]);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);

  // Per-session doc tracking
  const [uploadedDocs, setUploadedDocs] = useState([]);   // [{name, removable}]
  const [isUploading, setIsUploading] = useState(false);
  const pendingDocsRef = useRef([]);  // docs uploaded before a sessionId exists
  const hasQueriedRef = useRef(false); // whether a query has been made in this session

  // Persisted map: sessionId → [docName, ...]
  const [sessionDocsMap, setSessionDocsMap] = useState(() => {
    try {
      const saved = localStorage.getItem('sessionDocsMap');
      return saved ? JSON.parse(saved) : {};
    } catch { return {}; }
  });

  // Persist the map whenever it changes
  useEffect(() => {
    localStorage.setItem('sessionDocsMap', JSON.stringify(sessionDocsMap));
  }, [sessionDocsMap]);

  // When sessionId changes (e.g. first message creates one), flush pending docs
  useEffect(() => {
    if (sessionId && pendingDocsRef.current.length > 0) {
      const pending = [...pendingDocsRef.current];
      pendingDocsRef.current = [];
      setSessionDocsMap(prev => {
        const existing = prev[sessionId] || [];
        const merged = [...new Set([...existing, ...pending])];
        return { ...prev, [sessionId]: merged };
      });
    }
  }, [sessionId]);

  useEffect(() => {
    if (sessionId) localStorage.setItem('chatSessionId', sessionId);
    else localStorage.removeItem('chatSessionId');
  }, [sessionId]);

  const fetchChatHistory = useCallback(async () => {
    try {
      const res = await axios.get('http://127.0.0.1:8000/sessions');
      setChatHistory(res.data.sessions || []);
    } catch (err) { console.error('Failed to fetch chat history:', err); }
  }, []);

  useEffect(() => { fetchChatHistory(); }, [fetchChatHistory]);

  // On mount, restore docs for current session from the map
  useEffect(() => {
    if (sessionId && sessionDocsMap[sessionId]) {
      setUploadedDocs(sessionDocsMap[sessionId].map(name => ({ name, removable: false })));
      hasQueriedRef.current = true; // existing session = already queried
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // --- Chat Actions ---

  const startNewChat = async () => {
    setMessages([{ ...WELCOME_MSG, id: Date.now() }]);
    setSessionId(null);
    setUploadedDocs([]);
    pendingDocsRef.current = [];
    hasQueriedRef.current = false;
    setActivePdfPage(0); setSearchQuery(""); setPdfViewKey(0);

    try {
      await axios.post('http://127.0.0.1:8000/clear');
    } catch (e) {
      console.error("Failed to clear backend index:", e);
    }
  };

  const loadChat = async (targetSessionId) => {
    if (targetSessionId === sessionId) return;
    setIsLoadingHistory(true);
    try {
      const res = await axios.get(`http://127.0.0.1:8000/sessions/${targetSessionId}`);
      const turns = res.data.turns || [];
      const restored = [{ ...WELCOME_MSG, id: 0 }];
      turns.forEach((turn, idx) => {
        restored.push({ id: idx * 2 + 1, role: 'user', content: turn.query });
        restored.push({ id: idx * 2 + 2, role: 'ai', content: turn.response, points: turn.points || [] });
      });
      setMessages(restored);
      setSessionId(targetSessionId);

      // Restore that session's docs from the map
      const docNames = sessionDocsMap[targetSessionId] || [];
      setUploadedDocs(docNames.map(name => ({ name, removable: false })));
      hasQueriedRef.current = turns.length > 0;
      pendingDocsRef.current = [];
    } catch (err) { console.error('Failed to load chat:', err); }
    finally { setIsLoadingHistory(false); }
  };

  const deleteChat = async (targetSessionId) => {
    try {
      await axios.delete(`http://127.0.0.1:8000/sessions/${targetSessionId}`);
      setChatHistory(prev => prev.filter(s => s.session_id !== targetSessionId));
      // Clean up docs map
      setSessionDocsMap(prev => {
        const updated = { ...prev };
        delete updated[targetSessionId];
        return updated;
      });
      if (sessionId === targetSessionId) startNewChat();
    } catch (err) { console.error('Failed to delete chat:', err); }
  };

  // --- Upload & Remove ---

  const handleUpload = async (fileList) => {
    if (!fileList || fileList.length === 0) return;
    const formData = new FormData();
    const newNames = [];
    for (let i = 0; i < fileList.length; i++) {
      formData.append('files', fileList[i]);
      newNames.push(fileList[i].name);
    }
    // Pass current session_id so backend indexes into the right isolated pipeline
    if (sessionId) formData.append('session_id', sessionId);

    setIsUploading(true);
    try {
      await axios.post('http://127.0.0.1:8000/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });

      // Track docs per session
      if (sessionId) {
        setSessionDocsMap(prev => {
          const existing = prev[sessionId] || [];
          const merged = [...new Set([...existing, ...newNames])];
          return { ...prev, [sessionId]: merged };
        });
      } else {
        // No session yet — buffer until first message creates one
        pendingDocsRef.current = [...new Set([...pendingDocsRef.current, ...newNames])];
      }

      // Update display — all docs are always removable
      setUploadedDocs(prev => {
        const existingNames = new Set(prev.map(d => d.name));
        const newDocs = newNames.filter(n => !existingNames.has(n)).map(name => ({
          name, removable: true
        }));
        return [...prev, ...newDocs];
      });
    } catch (err) { console.error('Upload failed:', err); }
    finally { setIsUploading(false); }
  };

  const handleRemoveDoc = async (filename) => {
    try {
      await axios.delete(`http://127.0.0.1:8000/upload/${encodeURIComponent(filename)}`);
      setUploadedDocs(prev => prev.filter(d => d.name !== filename));
      // Remove from session map
      if (sessionId) {
        setSessionDocsMap(prev => {
          const existing = prev[sessionId] || [];
          return { ...prev, [sessionId]: existing.filter(n => n !== filename) };
        });
      } else {
        pendingDocsRef.current = pendingDocsRef.current.filter(n => n !== filename);
      }
    } catch (err) { console.error('Failed to remove doc:', err); }
  };

  // --- Streaming Chat ---

  const handleSendMessage = async (text) => {
    const userMsg = { id: Date.now(), role: 'user', content: text };
    setMessages(prev => [...prev, userMsg]);
    setIsTyping(true);

    // Mark all docs as non-removable (they've been used in a query)
    hasQueriedRef.current = true;
    setUploadedDocs(prev => prev.map(d => ({ ...d, removable: false })));

    const aiMsgId = Date.now() + 1;
    let streamStarted = false;

    try {
      const response = await fetch('http://127.0.0.1:8000/chat/stream', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${localStorage.getItem('token')}`,
        },
        body: JSON.stringify({ message: text, model: selectedModel, session_id: sessionId }),
      });

      if (!response.ok) {
        throw new Error(`Server returned ${response.status}: ${response.statusText}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let hasError = false;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        let eventType = '';
        for (const line of lines) {
          if (line.startsWith('event: ')) {
            eventType = line.slice(7).trim();
          } else if (line.startsWith('data: ') && eventType) {
            try {
              const data = JSON.parse(line.slice(6));
              if (eventType === 'session') {
                setSessionId(data.session_id);
              } else if (eventType === 'token') {
                if (!streamStarted) {
                  streamStarted = true;
                  setIsTyping(false);
                  setMessages(prev => [...prev, {
                    id: aiMsgId, role: 'ai', content: data.token, points: [], evidence: [], isStreaming: true
                  }]);
                } else {
                  setMessages(prev => prev.map(msg =>
                    msg.id === aiMsgId ? { ...msg, content: msg.content + data.token } : msg
                  ));
                }
              } else if (eventType === 'done') {
                setMessages(prev => prev.map(msg =>
                  msg.id === aiMsgId ? { ...msg, points: data.points || [], evidence: data.evidence || [], isStreaming: false } : msg
                ));
              } else if (eventType === 'error') {
                hasError = true;
                setIsTyping(false);
                setMessages(prev => {
                  if (!streamStarted) {
                    return [...prev, { id: aiMsgId, role: 'ai', content: `Error: ${data.message}`, isStreaming: false }];
                  }
                  return prev.map(msg =>
                    msg.id === aiMsgId ? { ...msg, content: msg.content + `\n\nError: ${data.message}`, isStreaming: false } : msg
                  );
                });
              }
            } catch (e) { /* skip malformed JSON */ }
            eventType = '';
          }
        }
      }
      setIsTyping(false);
      if (!hasError) {
        fetchChatHistory();
      }
    } catch (err) {
      console.error(err);
      setIsTyping(false);
      setMessages(prev => {
        if (!streamStarted) {
          return [...prev, { id: aiMsgId, role: 'ai', content: 'Sorry, I encountered an error.', isStreaming: false }];
        }
        return prev.map(msg =>
          msg.id === aiMsgId ? { ...msg, content: msg.content + '\n\n[Connection error]', isStreaming: false } : msg
        );
      });
    }
  };

  return (
    <div className="app-layout">
      <svg width="0" height="0" style={{ position: 'absolute' }}>
        <defs>
          <linearGradient id="adani-gradient" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop stopColor="var(--adani-blue, #0B74B0)" offset="0%" />
            <stop stopColor="var(--adani-purple, #75479C)" offset="50%" />
            <stop stopColor="var(--adani-red, #BD3861)" offset="100%" />
          </linearGradient>
        </defs>
      </svg>
      <Navbar onToggleSidebar={() => setIsSidebarOpen(!isSidebarOpen)} user={user} onLogout={onLogout} />
      <main className="main-content">
        <Sidebar
          isOpen={isSidebarOpen} config={config} setConfig={setConfig}
          onNewChat={startNewChat} chatHistory={chatHistory}
          activeSessionId={sessionId} onLoadChat={loadChat}
          onDeleteChat={deleteChat} isLoadingHistory={isLoadingHistory}
          uploadedDocs={uploadedDocs} onUpload={handleUpload}
          onRemoveDoc={handleRemoveDoc} isUploading={isUploading}
        />
        <ChatInterface
          messages={messages} onSendMessage={handleSendMessage}
          isTyping={isTyping}
          onCitationClick={(page, snippet) => {
            setActivePdfPage(page); setSearchQuery(snippet || "");
            setPdfViewKey(prev => prev + 1);
          }}
          pdfOpen={activePdfPage > 0 && pdfViewKey > 0}
          activePdfPage={activePdfPage} searchQuery={searchQuery}
          pdfViewKey={pdfViewKey}
          onClosePdf={() => { setActivePdfPage(0); setSearchQuery(""); setPdfViewKey(0); }}
          selectedModel={selectedModel} setSelectedModel={setSelectedModel}
          uploadedDocs={uploadedDocs} onUpload={handleUpload}
          onRemoveDoc={handleRemoveDoc} isUploading={isUploading}
        />
      </main>
    </div>
  );
}

export default App;
