import React, { useState, useEffect, useRef, useLayoutEffect } from 'react'
import { Search, Plus, ArrowUpRight, LogOut, MessageSquare, Trash2, X, ChevronRight, ChevronLeft, Mic, Users, Menu, Square } from 'lucide-react'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const CubotsLogo = () => (
  <div className="cubots-logo">
    <svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" style={{ flexShrink: 0 }}>
      <path d="M18 2L32 10V26L18 34L4 26V10L18 2Z" fill="#0f172a" />
      <text x="18" y="23" fill="#ffffff" fontSize="13" fontWeight="900" fontFamily="'Outfit', -apple-system, sans-serif" textAnchor="middle">cb</text>
    </svg>
    <span className="logo-text">cubots</span>
  </div>
)

export default function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [isChatting, setIsChatting] = useState(false)

  // User identity and modal state
  const [userEmail, setUserEmail] = useState(() => localStorage.getItem('cubot_user_email') || '')
  const [showEmailModal, setShowEmailModal] = useState(false)
  const [emailInput, setEmailInput] = useState('')
  const [isCheckboxChecked, setIsCheckboxChecked] = useState(false)
  const [pendingMessage, setPendingMessage] = useState(null)

  // Conversations history state
  const [conversations, setConversations] = useState(() => {
    const saved = localStorage.getItem('cubot_conversations')
    return saved ? JSON.parse(saved) : []
  })
  const [currentChatId, setCurrentChatId] = useState(null)
  const [isSidebarOpen, setIsSidebarOpen] = useState(false)
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(() => {
    return localStorage.getItem('cubot_sidebar_collapsed') === 'true'
  })
  const [showDeleteModal, setShowDeleteModal] = useState(false)
  const [chatIdToDelete, setChatIdToDelete] = useState(null)

  const [isListening, setIsListening] = useState(false)
  const recognitionRef = useRef(null)
  const stableInputRef = useRef('')

  useEffect(() => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition
    if (SpeechRecognition) {
      const rec = new SpeechRecognition()
      rec.continuous = true
      rec.interimResults = true
      rec.lang = 'en-IN'

      rec.onstart = () => {
        setIsListening(true)
      }

      rec.onresult = (event) => {
        let finalTranscript = ''
        let interimTranscript = ''

        for (let i = 0; i < event.results.length; ++i) {
          const transcript = event.results[i][0].transcript
          if (event.results[i].isFinal) {
            finalTranscript += transcript + ' '
          } else {
            interimTranscript += transcript
          }
        }

        const stableBase = stableInputRef.current ? stableInputRef.current.trim() : ''
        const fullTranscript = (finalTranscript + interimTranscript).trim()
        
        setInput(stableBase ? stableBase + ' ' + fullTranscript : fullTranscript)
      }

      rec.onerror = (e) => {
        console.error("Speech recognition error:", e)
        setIsListening(false)
      }

      rec.onend = () => {
        setIsListening(false)
        setTimeout(() => {
          if (inputRef.current) {
            inputRef.current.focus()
          }
        }, 50)
      }

      recognitionRef.current = rec
    }
  }, [])

  const toggleListening = () => {
    if (!recognitionRef.current) {
      alert("Voice input is not supported in this browser.")
      return
    }
    if (isListening) {
      recognitionRef.current.stop()
    } else {
      stableInputRef.current = input
      try {
        recognitionRef.current.start()
      } catch (err) {
        console.error(err)
      }
    }
  }

  const handleCloseClick = () => {
    if (isChatting) {
      handleNewChat()
    }
  }

  const toggleSidebarCollapse = () => {
    setIsSidebarCollapsed(prev => {
      const next = !prev
      localStorage.setItem('cubot_sidebar_collapsed', String(next))
      return next
    })
  }

  // Sidebar helpers
  const handleNewChat = () => {
    setMessages([])
    setCurrentChatId(null)
    setIsChatting(false)
    setIsSidebarOpen(false)
  }

  const handleLoadChat = (chatId) => {
    const chat = conversations.find(c => c.id === chatId)
    if (chat) {
      shouldForceScrollRef.current = 'instant'
      setMessages(chat.messages)
      setCurrentChatId(chatId)
      setIsChatting(true)
      setIsSidebarOpen(false)
    }
  }

  const handleDeleteClick = (chatId, e) => {
    e.stopPropagation()
    setChatIdToDelete(chatId)
    setShowDeleteModal(true)
  }

  const handleConfirmDelete = async () => {
    if (!chatIdToDelete) return
    const chatId = chatIdToDelete

    const updatedConvs = conversations.filter(c => c.id !== chatId)
    setConversations(updatedConvs)
    localStorage.setItem('cubot_conversations', JSON.stringify(updatedConvs))
    if (currentChatId === chatId) {
      handleNewChat()
    }

    setShowDeleteModal(false)
    setChatIdToDelete(null)

    try {
      await fetch(`${API_URL}/api/chats/${chatId}`, {
        method: 'DELETE'
      })
    } catch (error) {
      console.error("Error deleting chat from Qdrant:", error)
    }
  }

  const handleLogout = () => {
    localStorage.removeItem('cubot_user_email')
    setUserEmail('')
    handleNewChat()
  }

  const filteredConversations = conversations.filter(c => c.email?.trim().toLowerCase() === userEmail?.trim().toLowerCase())

  // Ref for scrolling container
  const chatThreadRef = useRef(null)
  const shouldForceScrollRef = useRef(null) // 'smooth', 'instant', or null
  const inputRef = useRef(null)

  // Auto focus input on mount, state transitions, or active chat change
  useEffect(() => {
    if (!showEmailModal && !showDeleteModal && inputRef.current) {
      inputRef.current.focus()
    }
  }, [showEmailModal, showDeleteModal, currentChatId, isChatting])

  // Global keydown listener to focus input when user starts typing anywhere
  useEffect(() => {
    const handleGlobalKeyDown = (e) => {
      // Ignore if a modal is open, or if the user is already focusing an input/textarea/select
      if (showEmailModal || showDeleteModal) return

      const activeElement = document.activeElement
      if (
        activeElement &&
        (activeElement.tagName === 'INPUT' ||
          activeElement.tagName === 'TEXTAREA' ||
          activeElement.tagName === 'SELECT' ||
          activeElement.isContentEditable)
      ) {
        return
      }

      // If mic is active and user presses Enter anywhere else (e.g. on the mic button), submit immediately
      if (e.key === 'Enter' && isListening && !e.shiftKey) {
        e.preventDefault()
        handleSend()
        return
      }

      // Ignore modifier keys
      if (e.ctrlKey || e.metaKey || e.altKey) return

      // Focus on standard printable characters (length 1)
      if (e.key.length === 1 && inputRef.current) {
        inputRef.current.focus()
      }
    }

    document.addEventListener('keydown', handleGlobalKeyDown)
    return () => {
      document.removeEventListener('keydown', handleGlobalKeyDown)
    }
  }, [showEmailModal, showDeleteModal, isListening, handleSend])

  // Simulated streaming/typewriter effect state
  const [streamingText, setStreamingText] = useState('')
  const [activeStreamingIndex, setActiveStreamingIndex] = useState(null)

  // Unified, jitter-free scroll-to-bottom management
  useLayoutEffect(() => {
    const container = chatThreadRef.current
    if (!container) return

    const threshold = 150 // px threshold to determine if user is near bottom
    const isNearBottom = container.scrollHeight - container.scrollTop - container.clientHeight <= threshold

    if (shouldForceScrollRef.current) {
      if (shouldForceScrollRef.current === 'smooth') {
        container.scrollTo({
          top: container.scrollHeight,
          behavior: 'smooth'
        })
      } else {
        container.scrollTop = container.scrollHeight
      }
      shouldForceScrollRef.current = null
    } else if (isNearBottom) {
      if (activeStreamingIndex !== null || streamingText) {
        // Pinned layout scrolling during streaming to prevent overlapping animation jitter
        container.scrollTop = container.scrollHeight
      } else {
        // Smooth scroll for new completed messages
        container.scrollTo({
          top: container.scrollHeight,
          behavior: 'smooth'
        })
      }
    }
  }, [messages, streamingText, isLoading])

  const fetchHistory = async (email) => {
    if (!email || email === 'guest') return
    try {
      const response = await fetch(`${API_URL}/api/history?email=${encodeURIComponent(email)}`)
      if (response.ok) {
        const data = await response.json()
        setConversations(data)
        localStorage.setItem('cubot_conversations', JSON.stringify(data))
      }
    } catch (error) {
      console.error("Error fetching chat history from Qdrant:", error)
    }
  }

  useEffect(() => {
    if (userEmail) {
      fetchHistory(userEmail)
    }
  }, [userEmail])

  const formatTimeAgo = (ts) => {
    if (!ts) return '';
    const seconds = ts > 2000000000 ? Math.floor(ts / 1000) : Math.floor(ts);
    const now = Math.floor(Date.now() / 1000);
    const diff = now - seconds;

    if (diff < 60) return 'just now';
    const mins = Math.floor(diff / 60);
    if (mins < 60) return `${mins}m ago`;
    const hours = Math.floor(mins / 60);
    if (hours < 24) return `${hours}h ago`;
    const days = Math.floor(hours / 24);
    return `${days}d ago`;
  }

  // Context pill suggestions for landing page
  const cubotsSuggestions = [
    "What can I ask you to do?",
    "Which one of my projects is performing the best?"
  ]

  // Sync guest conversations to the backend once logged in
  const syncGuestChats = async (newEmail) => {
    const guestChats = conversations.filter(c => c.email === 'guest')
    if (guestChats.length === 0) return

    // Update locally stored emails for guest chats
    const updatedConvs = conversations.map(c => {
      if (c.email === 'guest') {
        return { ...c, email: newEmail }
      }
      return c
    })
    setConversations(updatedConvs)
    localStorage.setItem('cubot_conversations', JSON.stringify(updatedConvs))

    // Sync all guest conversations to the backend Qdrant DB
    try {
      await Promise.all(
        guestChats.map(chat =>
          fetch(`${API_URL}/api/chats/sync`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json'
            },
            body: JSON.stringify({
              email: newEmail,
              chat_id: chat.id,
              messages: chat.messages.map(m => ({ role: m.role, content: m.content }))
            })
          })
        )
      )
      console.log('All guest chats synced successfully.')
    } catch (err) {
      console.error('Failed to sync guest chats:', err)
    }
  }

  // Handle guest continuation
  const handleContinueAsGuest = () => {
    localStorage.setItem('cubot_user_email', 'guest')
    setUserEmail('guest')
    setShowEmailModal(false)

    if (pendingMessage) {
      setTimeout(() => {
        handleSend(pendingMessage, 'guest')
        setPendingMessage(null)
      }, 100)
    }
  }

  // Submit email handler
  const handleEmailSubmit = async (e) => {
    e.preventDefault()
    if (!emailInput.trim() || !isCheckboxChecked) return

    const email = emailInput.trim().toLowerCase()
    const emailPattern = /^[^\s@]+@[^\s@]+\.[^\s@]+$/
    if (!emailPattern.test(email)) {
      alert("Please enter a valid email address.")
      return
    }

    if (userEmail === 'guest') {
      await syncGuestChats(email)
    }

    localStorage.setItem('cubot_user_email', email)
    setUserEmail(email)
    setShowEmailModal(false)
    await fetchHistory(email)

    if (pendingMessage) {
      setTimeout(() => {
        handleSend(pendingMessage, email)
        setPendingMessage(null)
      }, 100)
    }
  }

  // Handler for sending a message
  async function handleSend(textToSend, activeEmail = userEmail) {
    const text = textToSend || input
    if (!text.trim() || isLoading) return

    // Deactivate microphone if currently recording
    if (recognitionRef.current) {
      try {
        recognitionRef.current.abort()
      } catch (err) {
        console.error("Error aborting speech recognition:", err)
      }
      setIsListening(false)
    }

    // If the user email is not set, we open the email modal to identify the user
    if (!activeEmail) {
      setPendingMessage(text)
      setEmailInput('')
      setIsCheckboxChecked(false)
      setShowEmailModal(true)
      return
    }

    // Set transition state to active chat
    if (!isChatting) {
      setIsChatting(true)
    }

    shouldForceScrollRef.current = 'smooth'
    const newUserMessage = { role: 'user', content: text }
    const updatedMessages = [...messages, newUserMessage]
    
    setMessages(updatedMessages)
    setInput('')
    setIsLoading(true)
    setStreamingText('')
    setActiveStreamingIndex(null)

    // Save user message to conversations list immediately
    let activeChatId = currentChatId
    if (!activeChatId) {
      // Create new conversation thread
      const newChatId = 'chat_' + Date.now()
      const title = text.slice(0, 30) + (text.length > 30 ? '...' : '')
      const newChat = {
        id: newChatId,
        email: activeEmail,
        title: title,
        messages: [newUserMessage],
        timestamp: Date.now() / 1000
      }
      const updatedConvs = [newChat, ...conversations]
      setConversations(updatedConvs)
      localStorage.setItem('cubot_conversations', JSON.stringify(updatedConvs))
      setCurrentChatId(newChatId)
      activeChatId = newChatId
    } else {
      // Append user message to existing conversation thread
      const updatedConvs = conversations.map(c => {
        if (c.id === activeChatId) {
          return { ...c, messages: [...c.messages, newUserMessage], timestamp: Date.now() / 1000 }
        }
        return c
      })
      setConversations(updatedConvs)
      localStorage.setItem('cubot_conversations', JSON.stringify(updatedConvs))
    }

    try {
      // Send chat history to backend along with user email for mapping
      const response = await fetch(`${API_URL}/api/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          email: activeEmail === 'guest' ? null : activeEmail,
          chat_id: activeChatId,
          messages: updatedMessages.map(m => ({ role: m.role, content: m.content }))
        })
      })

      if (!response.ok) {
        throw new Error('Network error')
      }

      const data = await response.json()
      
      // Simulate real-time word-by-word streaming
      const words = data.content.split(' ')
      // Initialize with the first word immediately to prevent a layout contraction flicker
      let currentText = words[0] || ''
      setStreamingText(currentText)
      let currentWordIndex = 1
      
      const assistantMessageIndex = updatedMessages.length
      setActiveStreamingIndex(assistantMessageIndex)
      
      setIsLoading(false)

      const timer = setInterval(() => {
        if (currentWordIndex < words.length) {
          currentText += (currentWordIndex === 0 ? '' : ' ') + words[currentWordIndex]
          setStreamingText(currentText)
          currentWordIndex++
        } else {
          clearInterval(timer)
          // Add finalized message to list (with suggestions from API)
          const finalAssistantMessage = { 
            role: 'assistant', 
            content: data.content,
            suggestions: data.suggestions || []
          }
          setMessages(prev => {
            const nextMessages = [...prev, finalAssistantMessage]
            // Update the conversation history with final assistant response
            setConversations(prevConvs => {
              const updated = prevConvs.map(c => {
                if (c.id === activeChatId) {
                  return { ...c, messages: nextMessages, timestamp: Date.now() / 1000 }
                }
                return c
              })
              localStorage.setItem('cubot_conversations', JSON.stringify(updated))
              return updated
            })
            return nextMessages
          })
          setStreamingText('')
          setActiveStreamingIndex(null)
        }
      }, 15)

    } catch (error) {
      console.error(error)
      setIsLoading(false)
      
      const errorMessage = `Honestly, I had a slight connection hiccup trying to reach my brain. Let's try again in a second.`
      const finalAssistantMessage = { role: 'assistant', content: errorMessage }
      setMessages(prev => {
        const nextMessages = [...prev, finalAssistantMessage]
        // Save fallback error response to history
        setConversations(prevConvs => {
          const updated = prevConvs.map(c => {
            if (c.id === activeChatId) {
              return { ...c, messages: nextMessages }
            }
            return c
          })
          localStorage.setItem('cubot_conversations', JSON.stringify(updated))
          return updated
        })
        return nextMessages
      })
    }
  }

  // Handle enter key press
  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  // Message Content Renderer
  const renderMessageContent = (content, showCursor = false) => {
    if (!content) return null
    const lines = content.split('\n')

    const parseTextSegment = (text, keyPrefix) => {
      if (typeof text !== 'string') return [text]
      const regex = /(https?:\/\/[^\s\)]+|www\.[^\s\)]+|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}|\b[6-9]\d{9}\b|\b\d{4}-\d{7}\b)/
      const parts = text.split(regex)
      return parts.map((part, segIdx) => {
        const key = `${keyPrefix}-${segIdx}`
        if (segIdx % 2 === 1) {
          if (part.includes('@')) {
            return <a key={key} href={`mailto:${part}`} className="interactive-link email">{part}</a>
          }
          if (part.startsWith('http') || part.startsWith('www') || part.includes('.com')) {
            const href = part.startsWith('http') ? part : `https://${part}`
            // cubots.ai links show as branded "Cubots" label
            const isCubotsLink = part.includes('cubots.ai')
            const label = isCubotsLink ? 'Cubots' : part
            return <a key={key} href={href} target="_blank" rel="noopener noreferrer" className="interactive-link url">{label}</a>
          }
          if (/^\d/.test(part)) {
            const telNumber = part.replace(/[^\d+]/g, '')
            const dialNumber = telNumber.length === 10 ? `+91${telNumber}` : telNumber
            return <a key={key} href={`tel:${dialNumber}`} className="interactive-link phone">{part}</a>
          }
        }
        return part
      })
    }

    const parseInlineStyles = (text, lineKey) => {
      const parts = text.split(/\*\*([^*]+)\*\*/)
      return parts.flatMap((part, partIdx) => {
        const partKey = `${lineKey}-${partIdx}`
        if (partIdx % 2 === 1) {
          return <strong key={partKey}>{parseTextSegment(part, `${partKey}-s`)}</strong>
        }
        return parseTextSegment(part, partKey)
      })
    }

    // Group lines into semantic blocks so consecutive list items share a single ol/ul
    const blocks = []
    let i = 0
    while (i < lines.length) {
      const line = lines[i]
      const trimmed = line.trim()

      // Heading
      if (/^#{1,6}\s+/.test(trimmed)) {
        blocks.push({ type: 'heading', line, index: i })
        i++
        continue
      }

      // Unordered list — collect consecutive bullet items
      if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
        const items = []
        while (i < lines.length && (lines[i].trim().startsWith('- ') || lines[i].trim().startsWith('* '))) {
          items.push({ line: lines[i], index: i })
          i++
        }
        blocks.push({ type: 'ul', items })
        continue
      }

      // Ordered list — collect consecutive numbered items
      if (/^\d+\.\s+/.test(trimmed)) {
        const items = []
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items.push({ line: lines[i], index: i })
          i++
        }
        blocks.push({ type: 'ol', items })
        continue
      }

      // Empty line — skip
      if (trimmed === '') {
        blocks.push({ type: 'empty', index: i })
        i++
        continue
      }

      // Regular paragraph
      blocks.push({ type: 'p', line, index: i })
      i++
    }

    const lastLineIndex = lines.length - 1

    return blocks.map((block, bIdx) => {
      if (block.type === 'heading') {
        const match = block.line.match(/^#{1,6}/)
        const level = match ? match[0].length : 3
        const HeadingTag = `h${Math.min(level + 1, 6)}`
        const textContent = block.line.replace(/^#{1,6}\s+/, '')
        const isLast = block.index === lastLineIndex
        return (
          <HeadingTag key={bIdx} className="message-heading">
            {parseInlineStyles(textContent, `h-${bIdx}`)}
            {isLast && showCursor && <span className="streaming-cursor"></span>}
          </HeadingTag>
        )
      }

      if (block.type === 'ul') {
        return (
          <ul key={bIdx} className="message-ul">
            {block.items.map((item, iIdx) => {
              const textContent = item.line.replace(/^[\-\*]\s+/, '')
              const isLast = item.index === lastLineIndex
              return (
                <li key={iIdx}>
                  {parseInlineStyles(textContent, `ul-${bIdx}-${iIdx}`)}
                  {isLast && showCursor && <span className="streaming-cursor"></span>}
                </li>
              )
            })}
          </ul>
        )
      }

      if (block.type === 'ol') {
        // Render as bullet list — numbered lists are converted to bullets in this UI
        return (
          <ul key={bIdx} className="message-ul">
            {block.items.map((item, iIdx) => {
              const textContent = item.line.replace(/^\d+\.\s+/, '')
              const isLast = item.index === lastLineIndex
              return (
                <li key={iIdx}>
                  {parseInlineStyles(textContent, `ol-${bIdx}-${iIdx}`)}
                  {isLast && showCursor && <span className="streaming-cursor"></span>}
                </li>
              )
            })}
          </ul>
        )
      }

      if (block.type === 'empty') {
        return null
      }

      // Paragraph
      const isLast = block.index === lastLineIndex
      return (
        <p key={bIdx}>
          {parseInlineStyles(block.line, `p-${bIdx}`)}
          {isLast && showCursor && <span className="streaming-cursor"></span>}
        </p>
      )
    })
  }

  return (
    <div className={`app-container ${isChatting ? 'chat-mode' : 'hero-mode'} ${userEmail ? 'with-sidebar' : ''} ${isSidebarCollapsed ? 'sidebar-collapsed' : ''}`}>
      
      {/* Mobile Toggle Button */}
      {userEmail && (
        <button 
          className={`sidebar-mobile-toggle ${isSidebarOpen ? 'open' : ''}`}
          onClick={(e) => { e.stopPropagation(); setIsSidebarOpen(!isSidebarOpen); }}
          aria-label="Toggle Sidebar"
        >
          {isSidebarOpen ? <X size={18} /> : <Menu size={18} />}
        </button>
      )}

      {/* Persistent Collapsible Sidebar */}
      {userEmail && (
        <aside className={`sidebar-container ${isSidebarOpen ? 'open' : ''} ${isSidebarCollapsed ? 'collapsed' : ''}`} onClick={(e) => e.stopPropagation()}>
          <div className="sidebar-header">
            <div className="sidebar-brand-info">
              <CubotsLogo />
            </div>
            <button 
              className="sidebar-collapse-btn" 
              onClick={(e) => { e.stopPropagation(); toggleSidebarCollapse(); }} 
              title="Collapse Sidebar"
            >
              <ChevronLeft size={16} />
            </button>
          </div>

          <button className="new-chat-btn" onClick={handleNewChat}>
            <Plus size={16} />
            <span>New Chat</span>
          </button>

          <div className="sidebar-history-list">
            <div className="history-section-title">Recent Chats</div>
            {filteredConversations.length === 0 ? (
              <div className="history-empty-state">No conversations yet</div>
            ) : (
              filteredConversations.map((chat) => (
                <div key={chat.id} className={`history-item-wrapper ${currentChatId === chat.id ? 'active' : ''}`}>
                  <button className="history-item-btn" onClick={() => handleLoadChat(chat.id)}>
                    <MessageSquare size={14} className="history-icon" />
                    <span className="history-title-text">{chat.title}</span>
                    <span className="history-time-ago">{formatTimeAgo(chat.timestamp)}</span>
                  </button>
                  <button className="history-delete-btn" onClick={(e) => handleDeleteClick(chat.id, e)} title="Delete Chat"><Trash2 size={13} /></button>
                </div>
              ))
            )}
          </div>

          <div className="sidebar-profile-section">
            {userEmail === 'guest' ? (
              <div className="profile-info-wrapper">
                <div className="profile-avatar guest">G</div>
                <div className="profile-text-details">
                  <span className="profile-label">Guest Session</span>
                  <button 
                    className="profile-login-link-btn" 
                    onClick={() => { setShowEmailModal(true); setEmailInput(''); setIsCheckboxChecked(false); }}
                  >
                    Login to save history
                  </button>
                </div>
              </div>
            ) : (
              <div className="profile-info-wrapper">
                <div className="profile-avatar">{userEmail.charAt(0).toUpperCase()}</div>
                <div className="profile-text-details">
                  <span className="profile-label">Logged in as</span>
                  <span className="profile-email-text" title={userEmail}>{userEmail}</span>
                </div>
              </div>
            )}
            <button className="sidebar-logout-btn" onClick={handleLogout} title={userEmail === 'guest' ? 'Exit Guest Session' : 'Logout'}><LogOut size={16} /></button>
          </div>
        </aside>
      )}

      <div className="main-chat-workspace" onClick={() => { if (isSidebarOpen) setIsSidebarOpen(false); }}>
        
        {/* Floating Sidebar Open Button (Desktop only) */}
        {userEmail && isSidebarCollapsed && (
          <button 
            className="sidebar-desktop-toggle-open" 
            onClick={(e) => { e.stopPropagation(); toggleSidebarCollapse(); }}
            title="Expand Sidebar"
          >
            <ChevronRight size={18} />
          </button>
        )}

        {/* Header bar always present */}
        <header className="app-header" onClick={(e) => e.stopPropagation()}>
          <div className="header-left">
            {/* Placeholder to keep logo centered */}
          </div>
          
          <div className="header-center" onClick={(e) => { e.stopPropagation(); handleNewChat(); }} style={{ cursor: 'pointer' }}>
            <CubotsLogo />
          </div>
          
          <div className="header-right">
            <button className="close-btn-header" onClick={(e) => { e.stopPropagation(); handleCloseClick(); }} title={isChatting ? "Reset Chat" : "Close & Exit"}>
              <X size={18} />
            </button>
          </div>
        </header>
        
        {/* Landing Hero Section */}
        {!isChatting && (
          <section className="hero-section">
            <h1 className="hero-title">Build faster, <em>think deeper.</em></h1>
            <p className="hero-subtitle">Connect with our consulting team to automate workflows, build custom AI systems, and scale your operations</p>
          </section>
        )}

        {/* Chat Message Stream */}
        {isChatting && (
          <div className="chat-thread-container" ref={chatThreadRef}>
            {messages.map((msg, idx) => (
              <div key={idx} className={`message-row ${msg.role}`}>
                {msg.role === 'assistant' && (
                  <div className="avatar assistant">
                    <svg width="20" height="20" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                      <path d="M18 2L32 10V26L18 34L4 26V10L18 2Z" fill="#ffffff" />
                      <text x="18" y="23" fill="#0f172a" fontSize="13" fontWeight="900" fontFamily="'Outfit', -apple-system, sans-serif" textAnchor="middle">cb</text>
                    </svg>
                  </div>
                )}
                <div className="message-content-col">
                  <div className="message-bubble">{renderMessageContent(msg.content)}</div>
                  {/* Show suggestion chips only on last assistant message when not loading */}
                  {msg.role === 'assistant' && idx === messages.length - 1 && !isLoading && activeStreamingIndex === null && msg.suggestions && msg.suggestions.length > 0 && (
                    <div className="suggestion-chips-row">
                      {msg.suggestions.map((sug, sIdx) => (
                        <button
                          key={sIdx}
                          className="suggestion-chip"
                          onClick={() => handleSend(sug)}
                        >
                          {sug}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
                {msg.role === 'user' && (
                  <div className="avatar user"><Users size={18} /></div>
                )}
              </div>
            ))}

            {activeStreamingIndex !== null && streamingText && (
              <div className="message-row assistant streaming">
                <div className="avatar assistant">
                  <svg width="20" height="20" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M18 2L32 10V26L18 34L4 26V10L18 2Z" fill="#ffffff" />
                    <text x="18" y="23" fill="#0f172a" fontSize="13" fontWeight="900" fontFamily="'Outfit', -apple-system, sans-serif" textAnchor="middle">cb</text>
                  </svg>
                </div>
                <div className="message-bubble">{renderMessageContent(streamingText, true)}</div>
              </div>
            )}

            {isLoading && (
              <div className="message-row assistant loading">
                <div className="avatar assistant">
                  <svg width="20" height="20" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M18 2L32 10V26L18 34L4 26V10L18 2Z" fill="#ffffff" />
                    <text x="18" y="23" fill="#0f172a" fontSize="13" fontWeight="900" fontFamily="'Outfit', -apple-system, sans-serif" textAnchor="middle">cb</text>
                  </svg>
                </div>
                <div className="message-bubble">
                  <div className="typing-indicator">
                    <div className="typing-dot"></div><div className="typing-dot"></div><div className="typing-dot"></div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Input Box Container */}
        <div className={isChatting ? 'chatting-input-container' : 'hero-input-container'}>
          <div className="input-box-wrapper">
            <textarea
              ref={inputRef}
              className="input-box-textarea"
              placeholder="Ask anything"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isLoading && activeStreamingIndex === null}
              rows={isChatting ? 1 : 3}
            />
            <div className="input-actions-group">
              <button
                type="button"
                className={`mic-btn-circle ${isListening ? 'listening' : ''}`}
                onClick={toggleListening}
                title={isListening ? "Listening... click to stop/pause" : "Start voice input"}
              >
                {isListening ? <Square size={14} fill="currentColor" /> : <Mic size={18} />}
              </button>
              <button
                type="button"
                className="send-btn-circle"
                onClick={() => handleSend()}
                disabled={(isLoading && activeStreamingIndex === null) || !input.trim()}
                title="Send message"
              >
                <ChevronRight size={20} />
              </button>
            </div>
          </div>
        </div>

        {/* Suggestion cards for landing hero view */}
        {!isChatting && (
          <div className="suggestions-container">
            <span className="suggestions-title">Suggestions on what to ask Our AI</span>
            <div className="suggestions-row">
              {cubotsSuggestions.map((sugText, idx) => (
                <button
                  key={idx}
                  className="suggestion-item-pill"
                  onClick={() => handleSend(sugText)}
                >
                  {sugText}
                </button>
              ))}
            </div>
          </div>
        )}

      </div>

      {/* Email Collection Modal */}
      {showEmailModal && (
        <div className="email-modal-backdrop">
          <div className="email-modal-card">
            <div className="email-modal-logo">
              <CubotsLogo />
            </div>
            <h3 className="email-modal-title">Enter your Email to continue</h3>
            <p className="email-modal-subtitle">We collect this email solely to save and restore your conversation history.</p>
            <form onSubmit={handleEmailSubmit} className="email-modal-form">
              <div className="email-input-wrapper">
                <input type="email" required placeholder="name@company.com" value={emailInput} onChange={(e) => setEmailInput(e.target.value)} className="email-modal-input" autoFocus />
              </div>
              <div className="email-modal-guest-text-wrapper">
                <span className="email-modal-guest-or-text">or</span>
                <button type="button" onClick={handleContinueAsGuest} className="email-modal-guest-text-btn">
                  Continue as Guest
                </button>
              </div>
              <label className="email-modal-checkbox-label">
                <input type="checkbox" checked={isCheckboxChecked} onChange={(e) => setIsCheckboxChecked(e.target.checked)} className="email-modal-checkbox" />
                <span className="checkbox-text">I agree to provide my email to store and retrieve my conversation history.</span>
              </label>
              <div className="email-modal-actions">
                <button type="button" onClick={() => { setShowEmailModal(false); setPendingMessage(null) }} className="email-modal-btn cancel">Cancel</button>
                <button type="submit" disabled={!isCheckboxChecked || !emailInput.trim()} className="email-modal-btn submit">Confirm & Start</button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Delete Chat Confirmation Modal */}
      {showDeleteModal && (
        <div className="email-modal-backdrop">
          <div className="email-modal-card">
            <div className="email-modal-logo">
              <Trash2 size={20} className="delete-icon-accent" />
              <span className="sidebar-brand-name" style={{ marginLeft: '8px', fontWeight: 'bold' }}>Delete Chat</span>
            </div>
            <h3 className="email-modal-title">Delete this conversation?</h3>
            <p className="email-modal-subtitle">Are you sure you want to delete this conversation? This will permanently remove all messages from the history and database.</p>
            <div className="email-modal-actions">
              <button 
                type="button" 
                onClick={() => { setShowDeleteModal(false); setChatIdToDelete(null); }} 
                className="email-modal-btn cancel"
              >
                Cancel
              </button>
              <button 
                type="button" 
                onClick={handleConfirmDelete} 
                className="email-modal-btn delete-confirm-btn"
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
