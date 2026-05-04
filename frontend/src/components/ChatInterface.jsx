import React, { useState, useRef, useEffect } from 'react';
import { Send, FileText, X, ChevronDown, ZoomIn, ZoomOut, ChevronLeft, ChevronRight, Paperclip } from 'lucide-react';
import axios from 'axios';

function ChatInterface({ messages, onSendMessage, isTyping, onCitationClick, pdfOpen, activePdfPage, searchQuery, pdfViewKey, onClosePdf, selectedModel, setSelectedModel, uploadedDocs, onUpload, onRemoveDoc, isUploading }) {
  const [inputValue, setInputValue] = useState('');
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);
  const fileInputRef = useRef(null);
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [models, setModels] = useState({ cloud: [], local: [] });
  const modelMenuRef = useRef(null);
  const [pdfImageUrl, setPdfImageUrl] = useState(null);
  const [pdfLoading, setPdfLoading] = useState(false);

  useEffect(() => {
    axios.get('http://127.0.0.1:8000/models')
      .then(res => setModels(res.data))
      .catch(() => {
        setModels({
          cloud: [
            { id: 'llama-3.3-70b-versatile', name: 'Llama 3.3 70B', provider: 'groq', icon: '🦙' },
            { id: 'llama-3.1-8b-instant', name: 'Llama 3.1 8B', provider: 'groq', icon: '🦙' },
            { id: 'gemma2-9b-it', name: 'Gemma 2 9B', provider: 'groq', icon: '✨' },
            { id: 'gemini-2.5-flash', name: 'Gemini 2.5 Flash', provider: "google", icon: "🚀" }
          ],
          local: []
        });
      });
  }, []);

  // Fetch highlighted PDF page image when citation is clicked
  useEffect(() => {
    if (pdfOpen && activePdfPage > 0) {
      setPdfLoading(true);
      const url = `http://127.0.0.1:8000/pdf-page?page=${activePdfPage}&highlight=${encodeURIComponent(searchQuery || '')}`;
      setPdfImageUrl(url);
      setPdfLoading(false);
    }
  }, [pdfOpen, activePdfPage, searchQuery, pdfViewKey]);

  useEffect(() => {
    const handleClickOutside = (e) => {
      if (modelMenuRef.current && !modelMenuRef.current.contains(e.target)) setModelMenuOpen(false);
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const currentModel = [...models.cloud, ...models.local].find(m => m.id === selectedModel) || { name: 'Llama 3.3 70B', icon: '🦙' };

  const handleInput = (e) => {
    setInputValue(e.target.value);
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 200)}px`;
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSubmit(e); }
  };

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isTyping]);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!inputValue.trim()) return;
    onSendMessage(inputValue);
    setInputValue('');
    if (textareaRef.current) textareaRef.current.style.height = 'auto';
  };

  const handleAttachClick = () => fileInputRef.current?.click();
  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      onUpload(e.target.files);
      e.target.value = '';
    }
  };

  /* ── Citation Badge with Hover Tooltip ── */
  const SourceBadge = ({ pages, snippet, onCitClick }) => {
    if (!pages || pages.length === 0) return null;
    const primary = pages[0];
    const [showTooltip, setShowTooltip] = useState(false);
    const badgeRef = useRef(null);

    return (
      <span
        ref={badgeRef}
        onClick={() => onCitClick(primary, snippet)}
        onMouseEnter={() => setShowTooltip(true)}
        onMouseLeave={() => setShowTooltip(false)}
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          justifyContent: 'center',
          gap: '0.2rem',
          padding: '0 0.45rem',
          height: '1.35rem',
          borderRadius: '6px',
          background: 'linear-gradient(135deg, rgba(11,116,176,0.12), rgba(117,71,156,0.12))',
          color: 'var(--adani-blue)',
          fontSize: '0.72rem',
          fontWeight: '700',
          cursor: 'pointer',
          margin: '0 0.15rem',
          verticalAlign: 'baseline',
          transition: 'all 0.2s ease',
          position: 'relative',
          letterSpacing: '-0.01em',
        }}
      >
        <FileText size={10} style={{ stroke: 'var(--adani-blue)', flexShrink: 0 }} />
        p{primary}
        {showTooltip && snippet && (
          <div style={{
            position: 'absolute',
            bottom: 'calc(100% + 8px)',
            left: '50%',
            transform: 'translateX(-50%)',
            background: 'rgba(31, 41, 55, 0.96)',
            color: '#F9FAFB',
            padding: '0.6rem 0.75rem',
            borderRadius: '10px',
            fontSize: '0.78rem',
            lineHeight: 1.45,
            maxWidth: '280px',
            minWidth: '160px',
            width: 'max-content',
            boxShadow: '0 8px 30px rgba(0,0,0,0.25)',
            zIndex: 999,
            pointerEvents: 'none',
            whiteSpace: 'normal',
            animation: 'tooltipFadeIn 0.15s ease',
          }}>
            <div style={{ fontWeight: 600, marginBottom: '0.25rem', color: '#93C5FD', fontSize: '0.7rem' }}>
              📄 Page {primary} — Source Snippet
            </div>
            {snippet.substring(0, 200)}{snippet.length > 200 ? '…' : ''}
            <div style={{
              position: 'absolute',
              bottom: '-5px',
              left: '50%',
              transform: 'translateX(-50%) rotate(45deg)',
              width: '10px',
              height: '10px',
              background: 'rgba(31, 41, 55, 0.96)',
            }} />
          </div>
        )}
      </span>
    );
  };

  /* ── Render AI Message Content ── */
  const renderContent = (summary, points, onCitClick, evidence) => {
    let thinkContent = null;
    let mainContent = summary || "";

    const thinkMatch = mainContent.match(/<think>([\s\S]*?)<\/think>/);
    if (thinkMatch) {
      thinkContent = thinkMatch[1].trim();
      mainContent = mainContent.replace(/<think>[\s\S]*?<\/think>/, '').trim();
    }

    const renderInlineCitations = (text) => {
      if (!text) return null;

      // Process line by line for block-level elements (headings, lists)
      const lines = text.split('\n');
      const elements = [];
      let listBuffer = [];

      const flushList = (key) => {
        if (listBuffer.length > 0) {
          elements.push(
            <ul key={`list-${key}`} style={{ paddingLeft: '1.4rem', margin: '0.3rem 0' }}>
              {listBuffer.map((item, i) => (
                <li key={i} style={{ marginBottom: '0.2rem' }}>{renderInlineMarkdown(item)}</li>
              ))}
            </ul>
          );
          listBuffer = [];
        }
      };

      lines.forEach((line, idx) => {
        const headingMatch = line.match(/^(#{1,3})\s+(.*)/);
        const bulletMatch = line.match(/^[-*]\s+(.*)/);
        const numberedMatch = line.match(/^\d+\.\s+(.*)/);

        if (headingMatch) {
          flushList(idx);
          const level = headingMatch[1].length;
          const sizes = { 1: '1.1rem', 2: '1rem', 3: '0.95rem' };
          elements.push(
            <div key={idx} style={{ fontWeight: 700, fontSize: sizes[level] || '1rem', color: 'var(--text-primary)', margin: '0.5rem 0 0.2rem' }}>
              {renderInlineMarkdown(headingMatch[2])}
            </div>
          );
        } else if (bulletMatch || numberedMatch) {
          listBuffer.push((bulletMatch || numberedMatch)[1]);
        } else {
          flushList(idx);
          if (line.trim()) {
            elements.push(<div key={idx} style={{ marginBottom: '0.25rem' }}>{renderInlineMarkdown(line)}</div>);
          } else {
            elements.push(<div key={idx} style={{ height: '0.4rem' }} />);
          }
        }
      });
      flushList('end');
      return <>{elements}</>;
    };

    // Inline markdown: bold, italic, citations [pN]
    const renderInlineMarkdown = (text) => {
      if (!text) return null;
      // Split on bold (**text**), italic (*text*), and citations [pN]
      const parts = text.split(/(\*\*[^*]+\*\*|\*[^*]+\*|\[p\d+\])/g);
      return parts.map((part, idx) => {
        if (part.startsWith('**') && part.endsWith('**')) {
          return <strong key={idx}>{part.slice(2, -2)}</strong>;
        }
        if (part.startsWith('*') && part.endsWith('*')) {
          return <em key={idx}>{part.slice(1, -1)}</em>;
        }
        const citMatch = part.match(/\[p(\d+)\]/);
        if (citMatch) {
          const pageNum = parseInt(citMatch[1]);
          const relatedEvidence = evidence?.find(e => e.page === pageNum);
          const relatedPoint = points?.find(p => p.page === pageNum);
          const snippet = relatedEvidence?.text || relatedPoint?.text || '';
          return <SourceBadge key={idx} pages={[pageNum]} snippet={snippet} onCitClick={onCitClick} />;
        }
        return <span key={idx}>{part}</span>;
      });
    };


    // Separate Final Short Answer if present
    let finalShortAnswer = null;
    const fsaMatch = mainContent.match(/\*\*Final Short Answer:\*\*([\s\S]*?)$/);
    if (fsaMatch) {
      finalShortAnswer = fsaMatch[1].trim();
      mainContent = mainContent.replace(/\*\*Final Short Answer:\*\*[\s\S]*$/, '').trim();
    }

    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
        {/* Evidence Cards */}
        {evidence && evidence.length > 0 && (
          <div className="evidence-section">
            <div style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '0.4rem', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
              <FileText size={13} style={{ stroke: 'var(--adani-blue)' }} />
              Retrieved Evidence ({evidence.length} chunks)
            </div>
            <div className="evidence-scroll">
              {evidence.slice(0, 5).map((ev, idx) => (
                <div key={idx} className="evidence-card" onClick={() => onCitClick(ev.page, ev.text)}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.3rem' }}>
                    <span className="evidence-page-tag">📄 Page {ev.page}</span>
                    <span className="evidence-score" style={{
                      background: ev.score > 0.7 ? 'rgba(16,185,129,0.12)' : ev.score > 0.3 ? 'rgba(245,158,11,0.12)' : 'rgba(239,68,68,0.12)',
                      color: ev.score > 0.7 ? '#059669' : ev.score > 0.3 ? '#D97706' : '#DC2626',
                    }}>
                      {(ev.score * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="evidence-text">
                    {ev.text}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Thought Process (collapsible) */}
        {thinkContent && (
          <details className="think-block">
            <summary>💭 Thought Process</summary>
            <div style={{ marginTop: '0.4rem', whiteSpace: 'pre-wrap', opacity: 0.85 }}>{thinkContent}</div>
          </details>
        )}

        {/* Main Answer */}
        {mainContent && (
          <div style={{ lineHeight: 1.75, whiteSpace: 'pre-wrap' }} className="answer-content">
            {renderInlineCitations(mainContent)}
          </div>
        )}

        {/* Final Short Answer */}
        {finalShortAnswer && (
          <div className="final-short-answer">
            <div style={{ fontWeight: 700, fontSize: '0.82rem', marginBottom: '0.3rem', color: 'var(--adani-blue)' }}>
              ✨ Final Short Answer
            </div>
            <div style={{ fontSize: '0.92rem', lineHeight: 1.6 }}>
              {renderInlineCitations(finalShortAnswer)}
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className={`chat-interface glass-panel ${pdfOpen ? 'pdf-split' : ''}`}>
      <div className="chat-messages">
        {messages.map((msg) => (
          <div key={msg.id} className={`message-wrapper ${msg.role}`}>
            <div className={`message ${msg.role}${msg.isStreaming ? ' streaming' : ''}`}>
              {msg.role === 'ai' ? (
                <>
                  {renderContent(msg.content, msg.points, onCitationClick, msg.evidence)}
                  {msg.isStreaming && <span className="streaming-cursor" />}
                </>
              ) : <p>{msg.content}</p>}
            </div>
          </div>
        ))}
        {isTyping && (
          <div className="message-wrapper ai">
            <div className="message ai">
              <div className="typing-indicator">
                <div className="typing-dot"></div>
                <div className="typing-dot"></div>
                <div className="typing-dot"></div>
              </div>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* ── Highlighted PDF Viewer Panel ── */}
      {pdfOpen && (
        <div className="pdf-viewer-panel">
          <div className="pdf-viewer-header">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <FileText size={16} style={{ stroke: 'var(--adani-blue)' }} />
              <span style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                Page {activePdfPage}
              </span>
              {searchQuery && (
                <span style={{
                  fontSize: '0.7rem',
                  background: 'rgba(255, 236, 130, 0.35)',
                  padding: '0.15rem 0.5rem',
                  borderRadius: '100px',
                  color: '#92400E',
                  fontWeight: 500,
                }}>
                  Highlighted
                </span>
              )}
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
              <button onClick={() => onCitationClick(Math.max(1, activePdfPage - 1), searchQuery)} className="pdf-nav-btn" title="Previous page">
                <ChevronLeft size={14} />
              </button>
              <button onClick={() => onCitationClick(activePdfPage + 1, searchQuery)} className="pdf-nav-btn" title="Next page">
                <ChevronRight size={14} />
              </button>
              <button onClick={onClosePdf} className="pdf-close-btn" title="Close Preview">
                <X size={16} />
              </button>
            </div>
          </div>
          <div className="pdf-viewer-container" style={{ flex: 1, overflow: 'hidden', borderRadius: '12px', background: 'white', boxShadow: '0 4px 20px rgba(0,0,0,0.08)' }}>
            {pdfImageUrl ? (
              <iframe
                src={`${pdfImageUrl}#page=${activePdfPage}`}
                className="pdf-iframe"
                title="PDF Viewer"
                style={{ width: '100%', height: '100%', border: 'none' }}
              />
            ) : (
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: 'var(--text-secondary)' }}>
                {pdfLoading ? <div className="spinner-small" /> : "Select a citation to view the source document"}
              </div>
            )}
          </div>
        </div>
      )}

      {/* ── Chat Input ── */}
      <div className="chat-input-container">
        {/* Doc chips above the input bar */}
        {uploadedDocs && uploadedDocs.length > 0 && (
          <div className="doc-chips-bar">
            {uploadedDocs.map((doc) => (
              <div key={doc.name} className="doc-chip">
                <FileText size={12} />
                <span className="doc-chip-name">{doc.name}</span>
                {doc.removable && (
                  <button className="doc-chip-remove" onClick={() => onRemoveDoc(doc.name)} title="Remove document">
                    <X size={12} />
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
        <input type="file" accept=".pdf" multiple style={{ display: 'none' }} ref={fileInputRef} onChange={handleFileChange} />
        <form onSubmit={handleSubmit} className="chat-input-wrapper">
          <button type="button" className="attach-btn" onClick={handleAttachClick} disabled={isUploading} title="Attach documents">
            {isUploading ? <div className="spinner-small" /> : <Paperclip size={18} />}
          </button>
          <textarea
            ref={textareaRef} className="chat-input"
            placeholder="Ask a question about your data..."
            value={inputValue} onInput={handleInput} onKeyDown={handleKeyDown}
            rows={1} style={{ resize: 'none', overflowY: 'auto' }}
          />
          <div className="input-actions">
            <div className="model-picker" ref={modelMenuRef}>
              <button type="button" className="model-picker-btn" onClick={() => setModelMenuOpen(!modelMenuOpen)}>
                <span className="model-icon">{currentModel.icon}</span>
                <span className="model-name">{currentModel.name}</span>
                <ChevronDown size={14} style={{ opacity: 0.5, transform: modelMenuOpen ? 'rotate(180deg)' : 'none', transition: 'transform 0.2s' }} />
              </button>
              {modelMenuOpen && (
                <div className="model-dropdown">
                  <div className="model-dropdown-section">
                    <span className="model-section-label">Cloud Models</span>
                    {models.cloud.map(m => (
                      <button key={m.id} type="button" className={`model-option ${selectedModel === m.id ? 'active' : ''}`}
                        onClick={() => { setSelectedModel(m.id); setModelMenuOpen(false); }}>
                        <span className="model-option-icon">{m.icon}</span><span>{m.name}</span>
                      </button>
                    ))}
                  </div>
                  {models.local.length > 0 && (
                    <div className="model-dropdown-section">
                      <span className="model-section-label">Local Models</span>
                      {models.local.map(m => (
                        <button key={m.id} type="button" className={`model-option ${selectedModel === m.id ? 'active' : ''}`}
                          onClick={() => { setSelectedModel(m.id); setModelMenuOpen(false); }}>
                          <span className="model-option-icon">{m.icon}</span><span>{m.name}</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
            <button type="submit" className="send-button" disabled={!inputValue.trim()}>
              <Send size={16} />
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

export default ChatInterface;
