import React from 'react';
import { Database, User, Menu, Settings, LogOut } from 'lucide-react';

function Navbar({ onToggleSidebar, user, onLogout }) {
  return (
    <nav className="floating-navbar glass-panel">
      <div className="navbar-logo">
        <Database className="logo-icon" size={24} />
        <span className="logo-text">PowerMind</span>
      </div>
      <div className="navbar-links">
        <a href="#dashboard" className="nav-link active">Dashboard</a>
        <a href="#models" className="nav-link">Models</a>
        <a href="#settings" className="nav-link">Settings</a>
      </div>
      <div className="navbar-actions">
        <div className="icon-btn" onClick={onToggleSidebar} title="Toggle RAG Engine">
          <Settings size={20} />
        </div>
        {user && (
          <div className="user-badge" title={user.email}>
            <User size={16} />
            <span className="user-badge-name">{user.username}</span>
          </div>
        )}
        {onLogout && (
          <div className="icon-btn" onClick={onLogout} title="Sign out">
            <LogOut size={18} />
          </div>
        )}
        <div className="icon-btn mobile-menu"><Menu size={20} /></div>
      </div>
    </nav>
  );
}

export default Navbar;
