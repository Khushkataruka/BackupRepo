import React, { useRef, useState, useEffect } from 'react';
import { UploadCloud, Settings, FileText, CheckCircle, MessageSquarePlus, Trash2, Clock, ChevronDown, ChevronUp } from 'lucide-react';

function Sidebar({ isOpen, config, setConfig, onNewChat, chatHistory, activeSessionId, onLoadChat, onDeleteChat, isLoadingHistory, uploadedDocs, onUpload, onRemoveDoc, isUploading }) {
  const fileInputRef = useRef(null);
  const [toast, setToast] = useState(null);
  const [configOpen, setConfigOpen] = useState(false);

  useEffect(() => {
    if (toast) {
      const timer = setTimeout(() => setToast(null), 3000);
      return () => clearTimeout(timer);
    }
  }, [toast]);

  const handleUploadClick = () => { if (!isUploading) fileInputRef.current?.click(); };

  const handleFileChange = async (e) => {
    if (e.target.files && e.target.files.length > 0) {
      onUpload(e.target.files);
      e.target.value = '';
    }
  };

  const handleConfigChange = (e) => {
    const { name, value } = e.target;
    setConfig((prev) => ({ ...prev, [name]: parseInt(value) }));
  };

  const formatTimeAgo = (isoStr) => {
    if (!isoStr) return '';
    try {
      const date = new Date(isoStr);
      const now = new Date();
      const diffMin = Math.floor((now - date) / 60000);
      if (diffMin < 1) return 'Just now';
      if (diffMin < 60) return `${diffMin}m ago`;
      const diffHrs = Math.floor(diffMin / 60);
      if (diffHrs < 24) return `${diffHrs}h ago`;
      const diffDays = Math.floor(diffHrs / 24);
      if (diffDays === 1) return 'Yesterday';
      if (diffDays < 7) return `${diffDays}d ago`;
      return date.toLocaleDateString();
    } catch { return ''; }
  };

  return (
    <div className={`sidebar glass-panel ${isOpen ? 'open' : ''}`}>
      <div className="sidebar-header">
        <h2>PowerMind</h2>
        <p>Enterprise Knowledge Retrieval</p>
      </div>

      <button className="new-chat-btn" onClick={onNewChat}>
        <MessageSquarePlus size={18} />
        Start New Chat
      </button>

      {/* Chat History */}
      <div className="chat-history-section">
        <div className="chat-history-label"><Clock size={14} /><span>Recent Chats</span></div>
        <div className="chat-history-list">
          {chatHistory.length === 0 && <div className="chat-history-empty">No previous chats yet</div>}
          {chatHistory.map((session) => (
            <div key={session.session_id}
              className={`chat-history-item ${activeSessionId === session.session_id ? 'active' : ''}`}
              onClick={() => onLoadChat(session.session_id)}>
              <div className="chat-history-item-content">
                <span className="chat-history-title">{session.title || 'New Chat'}</span>
                <span className="chat-history-meta">{session.message_count} msg{session.message_count !== 1 ? 's' : ''} · {formatTimeAgo(session.updated_at)}</span>
              </div>
              <button className="chat-history-delete" onClick={(e) => { e.stopPropagation(); onDeleteChat(session.session_id); }} title="Delete chat">
                <Trash2 size={14} />
              </button>
            </div>
          ))}
        </div>
      </div>

      {/* Upload Zone */}
      <input type="file" accept=".pdf" multiple style={{ display: 'none' }} ref={fileInputRef} onChange={handleFileChange} />
      <div className="upload-zone" onClick={handleUploadClick} style={{ cursor: isUploading ? 'not-allowed' : 'pointer' }}>
        {isUploading ? <div className="spinner"></div> : <UploadCloud className="upload-icon" />}
        <p style={{ textAlign: 'center', color: 'var(--text-secondary)' }}>
          {isUploading ? "Uploading..." : "Click to upload documents"}<br />
          {!isUploading && <span style={{ fontSize: '0.8rem' }}>Multiple PDFs supported</span>}
        </p>
      </div>

      {uploadedDocs && uploadedDocs.length > 0 && (
        <div className="uploaded-files-list">
          {uploadedDocs.map((doc) => (
            <div key={doc.name} className="uploaded-file-item">
              <FileText size={16} style={{ color: 'var(--adani-blue)', flexShrink: 0 }} />
              <div style={{ flex: 1, minWidth: 0 }}>
                <p className="uploaded-file-name">{doc.name}</p>
              </div>
              <button
                onClick={() => onRemoveDoc(doc.name)}
                title="Remove document"
                style={{
                  background: 'none', border: 'none', cursor: 'pointer',
                  color: '#EF4444', padding: '2px 4px', borderRadius: '4px',
                  display: 'flex', alignItems: 'center', flexShrink: 0,
                  opacity: 0.7, transition: 'opacity 0.15s',
                }}
                onMouseEnter={e => e.currentTarget.style.opacity = 1}
                onMouseLeave={e => e.currentTarget.style.opacity = 0.7}
              >
                <Trash2 size={14} />
              </button>
            </div>
          ))}
        </div>
      )}

      {/* Collapsible Config */}
      <div className="config-group">
        <button className="config-toggle" onClick={() => setConfigOpen(!configOpen)}>
          <Settings size={16} /><span>Configuration</span>
          {configOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
        </button>
        {configOpen && (
          <div className="config-body">
            <div className="config-item">
              <label><span>Chunk Size</span><span>{config.chunkSize}</span></label>
              <input type="range" name="chunkSize" min="128" max="1024" step="64" value={config.chunkSize} onChange={handleConfigChange} />
            </div>
            <div className="config-item">
              <label><span>Top K Retrieval</span><span>{config.topK}</span></label>
              <input type="range" name="topK" min="1" max="10" step="1" value={config.topK} onChange={handleConfigChange} />
            </div>
          </div>
        )}
      </div>

      {toast && (
        <div className="toast-container">
          <div className={`toast ${toast.type}`}>{toast.message}</div>
        </div>
      )}
    </div>
  );
}

export default Sidebar;
