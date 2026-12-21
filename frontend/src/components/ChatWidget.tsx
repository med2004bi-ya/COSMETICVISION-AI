import { useEffect, useRef, useState, type FormEvent } from 'react';
import { request } from '../api/client';
import './ChatWidget.css';

type Selection = { batchId: number; trackId: number };
type Message = { role: 'user' | 'assistant'; text: string; product?: Selection };
type ChatReply = { answer: string };
const STORAGE_KEY = 'cosmeticvision-chat-session-v1';
const PRODUCT_EVENT = 'cosmeticvision:ask-product';

export function openProductChat(batchId: number, trackId: number) {
  window.dispatchEvent(new CustomEvent<Selection>(PRODUCT_EVENT, { detail: { batchId, trackId } }));
}

function readMessages(): Message[] {
  try {
    const value: unknown = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || '[]');
    if (!Array.isArray(value)) return [];
    return value.filter((item): item is Message =>
      item && (item.role === 'user' || item.role === 'assistant') && typeof item.text === 'string'
    ).slice(-100);
  } catch { return []; }
}

function ReplyText({ text }: { text: string }) {
  const cleaned = text.replace(/\s*\[\d+\]/g, '');
  return <div className="cv-chat__reply">{cleaned.split('\n').map((line, i) => {
    const content = line.replace(/^\s*#{1,6}\s*/, '').replace(/^\s*[-*]\s+/, '• ');
    return content.trim() ? <div key={i}>{content.split(/(\*\*[^*]+\*\*)/g).map((part, j) =>
      part.startsWith('**') && part.endsWith('**') ? <strong key={j}>{part.slice(2, -2)}</strong> : part
    )}</div> : <div key={i} className="cv-chat__space" />;
  })}</div>;
}

export function ChatWidget() {
  const [open, setOpen] = useState(false);
  const [product, setProduct] = useState<Selection | null>(null);
  const [messages, setMessages] = useState<Message[]>(readMessages);
  const [question, setQuestion] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const bottom = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const select = (event: Event) => {
      const selection = (event as CustomEvent<Selection>).detail;
      if (!selection || !Number.isSafeInteger(selection.batchId) || selection.batchId < 1 ||
          !Number.isSafeInteger(selection.trackId) || selection.trackId < 0) return;
      setProduct(selection);
      setOpen(true);
      setError('');
    };
    window.addEventListener(PRODUCT_EVENT, select);
    return () => window.removeEventListener(PRODUCT_EVENT, select);
  }, []);
  useEffect(() => {
    try { sessionStorage.setItem(STORAGE_KEY, JSON.stringify(messages.slice(-100))); } catch { /* Storage unavailable */ }
  }, [messages]);
  useEffect(() => {
    if (open) bottom.current?.scrollIntoView({ block: 'nearest' });
  }, [messages, open, busy]);
  useEffect(() => {
    if (open) input.current?.focus();
  }, [open, product]);

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = question.trim();
    if (!text || busy) return;
    const selected = product;
    setError('');
    setQuestion('');
    setMessages((old) => [...old, { role: 'user', text, product: selected ?? undefined }]);
    setBusy(true);
    try {
      const reply = await request<ChatReply>('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: text,
          ...(selected ? { batch_id: selected.batchId, track_id: selected.trackId } : {}),
        }),
      });
      setMessages((old) => [...old, { role: 'assistant', text: reply.answer, product: selected ?? undefined }]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Impossible de contacter le chatbot.');
      setQuestion(text);
    } finally { setBusy(false); }
  }

  return <div className="cv-chat">
    {open && <section className="cv-chat__panel" aria-label="Assistant CosmeticVision">
      <header className="cv-chat__header">
        <div><strong>Assistant CosmeticVision</strong><small>Inspection et documentation</small></div>
        <button type="button" className="cv-chat__icon" onClick={() => setOpen(false)} aria-label="Réduire le chat">−</button>
      </header>
      <div className="cv-chat__context">
        {product ? <>
          <span>Flacon #{product.trackId} · Lot #{product.batchId}</span>
          <button type="button" onClick={() => setProduct(null)} aria-label="Quitter la sélection">✕</button>
        </> : <span>Conversation générale</span>}
      </div>
      <div className="cv-chat__messages" role="log" aria-live="polite">
        {messages.length === 0 && <div className="cv-chat__welcome">Bonjour ! Comment puis-je vous aider ?</div>}
        {messages.map((message, index) => <div key={index} className={'cv-chat__message cv-chat__message--' + message.role}>
          {message.product && <small className="cv-chat__tag">Flacon #{message.product.trackId} · Lot #{message.product.batchId}</small>}
          {message.role === 'assistant' ? <ReplyText text={message.text} /> : message.text}
        </div>)}
        {busy && <p className="cv-chat__welcome">Réponse en cours…</p>}
        <div ref={bottom} />
      </div>
      {error && <p className="cv-chat__error" role="alert">{error}</p>}
      <form className="cv-chat__form" onSubmit={send}>
        <input ref={input} value={question} maxLength={1000} onChange={(e) => setQuestion(e.target.value)}
          placeholder={product ? 'Question sur ce flacon…' : 'Votre question…'} aria-label="Votre question" disabled={busy} />
        <button type="submit" disabled={busy || !question.trim()}>Envoyer</button>
      </form>
      <button type="button" className="cv-chat__clear" disabled={busy} onClick={() => {
        setMessages([]); setError(''); setQuestion('');
      }}>Effacer la conversation</button>
    </section>}
    <button type="button" className="cv-chat__launcher" onClick={() => setOpen(!open)}
      aria-label={open ? 'Réduire le chat' : 'Ouvrir le chat'} aria-expanded={open}>
      {open ? '−' : <svg viewBox="0 0 24 24" width="27" height="27" fill="none" stroke="currentColor"
        strokeWidth="1.8" aria-hidden="true"><path d="M4 5h16v12H9l-5 4V5Z" strokeLinejoin="round" />
        <path d="M8 10h8M8 13h5" strokeLinecap="round" /></svg>}
    </button>
  </div>;
}
