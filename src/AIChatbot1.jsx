import React, { useEffect, useState } from 'react';
import { Bot, X, Send } from 'lucide-react';
import './AIChatbot1.css'; 

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

function coachGreeting(user) {
  const name = user?.display_name?.trim() || user?.email?.split('@')[0];
  return name
    ? `Hello ${name}! I'm your GymXP coach. I can help with all your needs to ensure the GAINS dont STALL!!!. I can update your profile or build a meal plan. How would you like to proceed?`
    : "Hi! I'm your GymXP coach. I can help with all your needs but unless you Sign in :)";
}

function AIChatbot1({ user, onProfileUpdated, onNutritionPlanUpdated }) {
  const [isOpen, setIsOpen] = useState(false);
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState([
    { text: coachGreeting(user), sender: 'ai' }
  ]);
  const [isSending, setIsSending] = useState(false);

  
  useEffect(() => {
    setMessages((current) => (
      current.length === 1 && current[0].sender === 'ai'
        ? [{ ...current[0], text: coachGreeting(user) }]
        : current
    ));
  }, [user]);

  const handleSend = async (e) => {
    e.preventDefault();
    if (!input.trim()) return;

    const userText = input.trim();



    setMessages((prev) => [...prev, { text: userText, sender: 'user' }]);
    setInput('');
    setIsSending(true);


    const token = localStorage.getItem("userToken");

    try {
      const response = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${token}` 
        },
        body: JSON.stringify({ message: userText })
      });

      const data = await response.json();

      if (response.ok) {
        setMessages((prev) => [...prev, { text: data.reply, sender: 'ai' }]);
        if (data.effects?.profile_updated) onProfileUpdated?.();
        if (data.effects?.nutrition_plan_updated) onNutritionPlanUpdated?.();
      } else {
        setMessages((prev) => [...prev, { text: "Please sign in to talk with your GymXP Coach!", sender: 'ai' }]);
      }
    } catch (error) {
      setMessages((prev) => [...prev, { text: "Cannot reach the Python server!", sender: 'ai' }]);
    } finally {
      setIsSending(false);
    }
  };

  return (
    <div className="ai-chatbot-container">
      {isOpen ? (
        <div className="ai-chat-window">
          <div className="ai-chat-header">
            <div className="ai-header-info">
              <Bot size={20} />
              <span>GymXP Coach</span>
            </div>
            <button onClick={() => setIsOpen(false)} className="close-btn">
              <X size={20} />
            </button>
          </div>

          <div className="ai-chat-messages">
            {messages.map((msg, index) => (
              <div key={index} className={`message-bubble ${msg.sender}`}>
                {msg.text}
              </div>
            ))}
          </div>

          <form className="ai-chat-input-area" onSubmit={handleSend}>
            <input 
              type="text" 
              placeholder="e.g. Make me a high-protein meal plan" 
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={isSending}
            />
            <button type="submit" className="send-btn" disabled={isSending} aria-label="Send message">
              <Send size={18} />
            </button>
          </form>
        </div>
      ) : (
        <button className="ai-chat-toggle" onClick={() => setIsOpen(true)}>
          <Bot size={28} />
        </button>
      )}
    </div>
  );
}

export default AIChatbot1;
