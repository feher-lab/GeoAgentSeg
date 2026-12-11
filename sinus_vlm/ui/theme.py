"""Visual identity: a radiology light box on cool mineral paper.

The 3D viewer is the only dark surface (a film light box); everything around it is
quiet and light. UI text is IBM Plex Sans; the assistant's clinical summaries are
set in Source Serif 4 so they read like a report, not like interface chrome.

Palette: bone #EEF1F3 (page), paper #FFFFFF (conversation sheet), light box
#13222F (viewer), ink #13202A, slate #5A6976, rule #D5DCE2, action #0E6F6A,
patient left #2BC7B4, patient right #F29340.
"""
from html import escape

import streamlit as st

LEFT_COLOR = '#2BC7B4'
RIGHT_COLOR = '#F29340'
ADDED_COLOR = '#4ADE80'
REMOVED_COLOR = '#F87171'
TONES = {'ok': ('#DDF1EE', '#0B5E59'), 'warn': ('#FBEBD9', '#8A4B0F'), 'bad': ('#F8E0E0', '#8F1D1D'),
         'run': ('#DDE9F6', '#1D4E80'), 'idle': ('#E6EBEF', '#3F4E5A'), 'brand': ('#DDF1EE', '#0B5E59')}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
:root { --ink:#13202A; --slate:#5A6976; --rule:#D5DCE2; --paper:#FFFFFF; --bone:#EEF1F3; --box:#13222F; --action:#0E6F6A; }
.stApp { background: var(--bone); }
.block-container { padding-top: 2.6rem; padding-bottom: 2rem; max-width: 1520px; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { border-right: 1px solid var(--rule); }
[data-testid="stSidebar"] h4 { font-size: .95rem; font-weight: 600; margin: 1.1rem 0 .35rem 0; color: var(--ink); }

/* workspace header */
.ws-head { display:flex; align-items:flex-end; justify-content:space-between; gap:2rem;
  padding: 0 .25rem .9rem .25rem; border-bottom: 1px solid var(--rule); margin-bottom: 1.1rem; }
.ws-head h1 { font-size: 1.6rem; font-weight: 600; letter-spacing: -.015em; color: var(--ink); margin: 0; padding: 0; line-height: 1.15; }
.ws-head p { margin: .3rem 0 0 0; color: var(--slate); font-size: .9rem; }
.ws-meta { display:flex; gap: 1.6rem; color: var(--slate); font-size: .84rem; white-space: nowrap; }
.ws-meta b { display:block; color: var(--ink); font-weight: 500; font-size: .92rem; }

/* light box (viewer) */
.st-key-viewer { background: var(--box); border-radius: 20px; padding: .4rem .4rem .2rem .4rem;
  box-shadow: inset 0 0 120px rgba(80,140,170,.10); }
.lightbox-empty { display:grid; place-items:center; text-align:center; border-radius: 16px;
  background: radial-gradient(ellipse at 50% 38%, #1D3446 0%, var(--box) 68%); color:#8FA3B3; }
.lightbox-empty b { display:block; color:#E3ECF2; font-size: 1.15rem; font-weight: 500; margin-bottom: .4rem; }
.lightbox-empty span { font-size: .9rem; }
.viewer-bar { display:flex; flex-wrap:wrap; align-items:center; gap: .4rem 1.3rem; color: var(--slate); font-size: .84rem; padding-top: .45rem; }
.viewer-bar span { white-space: nowrap; }
.viewer-bar .hint { margin-left: auto; }
.viewer-bar i { display:inline-block; width:.7rem; height:.7rem; border-radius:50%; margin-right:.4rem; vertical-align:-1px; }

/* conversation: a chat window - header, tinted thread, bubbles, composer */
.st-key-chat { background: var(--paper); border: 1px solid var(--rule); border-radius: 20px; padding: 0 0 .8rem 0;
  box-shadow: 0 10px 30px rgba(19,34,47,.07); overflow: hidden; gap: 0; }
.st-key-chat > div { padding-left: 1rem; padding-right: 1rem; }
.chat-head { display:flex; align-items:center; gap:.75rem; margin: 0 -1rem; padding: .85rem 1.1rem;
  background: linear-gradient(180deg, #F7FAFB 0%, #FFFFFF 100%); border-bottom: 1px solid var(--rule); }
.chat-mark { width: 2.6rem; height: 2.6rem; border-radius: 50%; flex: none; box-shadow: 0 2px 6px rgba(11,79,75,.28); }
.chat-who { flex: 1; min-width: 0; }
.chat-who b { display:block; font-size: 1.02rem; font-weight: 600; color: var(--ink); line-height: 1.2; }
.chat-who span { font-size: .8rem; color: var(--slate); }
.chat-who i { display:inline-block; width:.5rem; height:.5rem; border-radius:50%; margin-right:.4rem; vertical-align: 1px; }
.chat-model { font-size: .74rem; color: var(--slate); border: 1px solid var(--rule); border-radius: 999px; padding: .2rem .65rem;
  white-space: nowrap; max-width: 11rem; overflow: hidden; text-overflow: ellipsis; }
.st-key-thread { background: #F3F6F8; margin: 0 -1rem; padding: .6rem 1rem .4rem 1rem; }
/* A message row: avatar + a full-width transparent column; the BUBBLE is the block inside it,
   sized to its content and pushed to the left (assistant) or to the right (user). */
[data-testid="stChatMessage"] { background: transparent; padding: .28rem 0; gap: .5rem; align-items: flex-end; }
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] { flex: 1 1 0; min-width: 0; margin: 0; padding: 0;
  background: transparent; border: 0; box-shadow: none; display: flex; flex-direction: column; align-items: flex-start; }
[data-testid="stChatMessageContent"] > [data-testid="stVerticalBlock"] { width: fit-content; max-width: 86%; flex: 0 0 auto;
  background: var(--paper); border: 1px solid #E1E7EC; border-radius: 18px 18px 18px 5px; padding: .6rem .95rem .5rem .95rem;
  box-shadow: 0 1px 2px rgba(19,34,47,.06), 0 4px 14px rgba(19,34,47,.04); }
[data-testid="stChatMessageContent"] > [data-testid="stVerticalBlock"]:has([data-testid="stProgress"]) { width: 72%; }
[data-testid="stChatMessageContent"] > [data-testid="stVerticalBlock"]:has(.rx-files),
[data-testid="stChatMessageContent"] > [data-testid="stVerticalBlock"]:has(.rx-report) { width: 86%; }
[data-testid="stChatMessage"]:has(.from-me) { flex-direction: row-reverse; }
[data-testid="stChatMessage"]:has(.from-me) [data-testid="stChatMessageContent"] { align-items: flex-end; }
[data-testid="stChatMessage"]:has(.from-me) [data-testid="stChatMessageContent"] > [data-testid="stVerticalBlock"] {
  background: linear-gradient(160deg, #12827B 0%, var(--action) 60%, #0B5A56 100%); border-color: transparent;
  border-radius: 18px 18px 5px 18px; max-width: 78%; box-shadow: 0 2px 8px rgba(14,111,106,.28); }
[data-testid="stChatMessage"]:has(.from-me) [data-testid="stChatMessageContent"] p,
[data-testid="stChatMessage"]:has(.from-me) [data-testid="stChatMessageContent"] li { color: #fff; text-align: right; }
[data-testid="stChatMessage"]:has(.from-me) [data-testid="stCaptionContainer"] p { color: rgba(255,255,255,.75); text-align: right; }
[data-testid="stChatMessage"] [data-testid="stElementContainer"]:has(.from-me) { display: none; }
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] { margin-top: -.5rem; }
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p { font-size: .68rem; color: #8492A0; }
[data-testid="stChatMessage"] [data-testid="stProgress"] > div > div > div > div { background: var(--action); }
[data-testid="stChatMessageContent"] [data-testid="stVerticalBlock"] { gap: .4rem; }
[data-testid="stChatInput"] > div { border-radius: 999px; }
[data-testid="stChatMessage"]:has(.from-me) { flex-direction: row-reverse; }
[data-testid="stChatMessage"]:has(.from-me) [data-testid="stChatMessageContent"] { margin-left: auto; text-align: right; }
[data-testid="stChatMessage"]:has(.from-me) [data-testid="stChatMessageContent"] * { text-align: right; }
[data-testid="stChatMessage"]:has(.from-me) [data-testid="stMarkdownContainer"] { width: 100%; }
[data-testid="stChatMessage"] > img, [data-testid="stChatMessage"] > div:first-child img { width: 2.1rem; height: 2.1rem; border-radius: 50%;
  object-fit: cover; box-shadow: 0 1px 4px rgba(19,34,47,.22); }
.from-me { display: none; }
.side-brand, .side-user { display:flex; align-items:center; gap:.7rem; }
.side-brand { padding: .1rem 0 .9rem 0; border-bottom: 1px solid var(--rule); margin-bottom: .8rem; }
.side-brand img { width: 2.5rem; height: 2.5rem; }
.side-brand b { display:block; font-size: 1.02rem; font-weight: 600; color: var(--ink); line-height: 1.2; }
.side-brand span, .side-user span { font-size: .76rem; color: var(--slate); }
.side-user { background: #fff; border: 1px solid var(--rule); border-radius: 14px; padding: .55rem .7rem; }
.side-user img { width: 2.3rem; height: 2.3rem; border-radius: 50%; object-fit: cover; }
.side-user b { display:block; font-size: .92rem; font-weight: 600; color: var(--ink); line-height: 1.2; }
.gate-logo { width: 3.4rem; height: 3.4rem; margin-top: 2.2rem; }
.rx-from { font-size: .7rem; font-weight: 600; letter-spacing: .01em; color: var(--action); margin-bottom: .15rem; }
.rx-report { font-family: 'Source Serif 4', Georgia, 'Songti SC', serif; font-size: 1.02rem; line-height: 1.62;
  color: var(--ink); border-left: 3px solid var(--action); padding: .1rem 0 .1rem .95rem; }
.rx-report p { margin: 0 0 .6rem 0; }
.rx-report .rx-label { font-family: 'IBM Plex Sans', sans-serif; font-size: .78rem; color: var(--slate); margin-bottom: .35rem; }
.rx-proposal { border: 1px solid var(--rule); background: #F5F8F9; border-radius: 14px; padding: .7rem .9rem; }
.rx-proposal .rx-label { font-size: .8rem; color: var(--slate); margin-bottom: .2rem; }
.rx-proposal i { display:inline-block; width:.62rem; height:.62rem; border-radius:50%; margin: 0 .3rem 0 .8rem; vertical-align:-1px; }
.rx-tag { font-size: .74rem; font-weight: 500; padding: .08rem .5rem; border-radius: 999px; margin-left: .35rem; }
.rx-muted { color: var(--slate); font-size: .84rem; }
.rx-sources { margin-top: .1rem; font-size: .78rem; color: var(--slate); }
.rx-sources span { font-weight: 600; color: var(--action); }
.rx-sources ol { margin: .2rem 0 .3rem 1.1rem; padding: 0; }
.rx-sources a { color: var(--action); word-break: break-word; }
.rx-sources em { display:block; font-style: normal; font-size: .7rem; color: #8492A0; }
[data-testid="stChatMessageContent"] > [data-testid="stVerticalBlock"]:has([data-testid="stExpander"]),
[data-testid="stChatMessageContent"] > [data-testid="stVerticalBlock"]:has([data-testid="stCode"]) { width: 86%; }
.rx-files { margin: .1rem 0 .3rem 0; }
.rx-files .rx-folder { font-size: .76rem; color: var(--slate); word-break: break-all; margin-bottom: .45rem; }
.rx-file { display:flex; align-items:center; gap:.65rem; padding: .45rem .1rem; border-top: 1px solid #E8EDF1; }
.rx-file:first-of-type { border-top: 0; }
.rx-ext { flex:none; min-width: 2.9rem; text-align:center; font-size: .68rem; font-weight: 600; padding: .28rem .35rem;
  border-radius: 7px; background: #DDF1EE; color: #0B5E59; }
.rx-file b { display:block; font-size: .86rem; font-weight: 500; color: var(--ink); word-break: break-all; }
.rx-file span { font-size: .72rem; color: var(--slate); }
[data-testid="stChatInput"] { border-radius: 999px; border: 1px solid var(--rule); background: #F7F9FA; }
[data-testid="stChatInput"]:focus-within { border-color: var(--action); box-shadow: 0 0 0 3px rgba(14,111,106,.12); }
.st-key-chat [data-testid="stPills"] button { border-radius: 999px; font-size: .8rem; }

/* entry gate */
.gate h1 { font-size: 2.1rem; font-weight: 600; letter-spacing: -.02em; color: var(--ink); margin: 2.5rem 0 .4rem 0; }
.gate p { color: var(--slate); font-size: 1rem; max-width: 34rem; line-height: 1.55; margin-bottom: 1.4rem; }

/* legacy helpers still used by the compatibility page */
.svlm-section { font-size:1rem; font-weight:600; color:var(--ink); margin:.2rem 0 .5rem 0; }
.svlm-section small { font-weight:400; color:var(--slate); margin-left:.5rem; font-size:.8rem; }
.svlm-pill { display:inline-block; font-size:.76rem; font-weight:500; padding:.12rem .55rem; border-radius:999px; }
"""


def apply_theme():
    st.html(f'<style>{CSS}</style>')


def pill(text, tone='idle'):
    bg, fg = TONES.get(tone, TONES['idle'])
    return f'<span class="svlm-pill" style="background:{bg};color:{fg}">{escape(str(text))}</span>'


def tag(text, tone='idle'):
    bg, fg = TONES.get(tone, TONES['idle'])
    return f'<span class="rx-tag" style="background:{bg};color:{fg}">{escape(str(text))}</span>'


def section(title, note=''):
    st.html(f'<div class="svlm-section">{escape(title)}' + (f'<small>{escape(note)}</small>' if note else '') + '</div>')


def hero(title, subtitle='', chips=(), mark='', compact=True):
    from .brand import LOGO
    st.html(f'<div class="gate"><img class="gate-logo" src="{LOGO}" alt=""><h1 style="margin-top:.9rem">{escape(title)}</h1><p>{escape(subtitle)}</p></div>')

