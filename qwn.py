import customtkinter as ctk
import torch
import re
from threading import Thread
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList
from turboquant import TurboQuantCache
import pypdf
from tkinter import filedialog
import json
import os
from datetime import datetime
from pathlib import Path

class StopGenerationCriteria(StoppingCriteria):
    def __init__(self, app_instance):
        self.app_instance = app_instance

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return not self.app_instance.generating

model_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)

model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_id)
kv_cache = TurboQuantCache(bits=4)
history = [{"role": "system", "content": "You are a professional coder and security expert."}]

# --- GUI Class ---
class ChatApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("TurboQuant WAF Assistant")
        self.geometry("1200x700")
        ctk.set_appearance_mode("dark")

        # Chat history setup
        self.chat_history_dir = Path(__file__).parent / "chat_history"
        self.chat_history_dir.mkdir(exist_ok=True)
        self.current_conversation = None
        self.conversation_file = None
        self.conversation_buttons = {}

        # Grid Configuration - 2 columns: sidebar and main chat
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=0)  # Left sidebar - fixed width
        self.grid_columnconfigure(1, weight=1)  # Right - main chat area

        # ===== LEFT SIDEBAR =====
        self.sidebar = ctk.CTkFrame(self, fg_color="#1a1a1a", corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        self.sidebar.grid_rowconfigure(1, weight=1)
        self.sidebar.grid_columnconfigure(0, weight=1)

        # New Chat button at top of sidebar
        self.new_chat_button = ctk.CTkButton(
            self.sidebar,
            text="+ New Chat",
            command=self.new_chat,
            font=("Inter", 12, "bold"),
            fg_color="#3d3d3d",
            hover_color="#4d4d4d",
            height=40
        )
        self.new_chat_button.grid(row=0, column=0, sticky="ew", padx=10, pady=10)

        # Scrollable frame for conversations list
        self.conversations_scrollable = ctk.CTkScrollableFrame(
            self.sidebar,
            fg_color="#1a1a1a",
            label_text="Conversations",
            label_font=("Inter", 11, "bold")
        )
        self.conversations_scrollable.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        self.conversations_scrollable.grid_columnconfigure(0, weight=1)

        # ===== RIGHT MAIN AREA =====
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=0, pady=0)
        self.main_frame.grid_rowconfigure(0, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1)

        # Layout: Chat display textbox
        self.chat_display = ctk.CTkTextbox(self.main_frame, state="disabled", font=("Inter", 14))
        self.chat_display.grid(row=0, column=0, sticky="nsew", padx=20, pady=(20, 10))
        
        # Configure tags for markdown with Inter font
        self.chat_display._textbox.tag_configure("bold", font=("Inter", 14, "bold"))
        self.chat_display._textbox.tag_configure("heading", font=("Inter", 18, "bold"), foreground="#4a9eff")

        # State for generation and parsing
        self.file_context = ""
        self.generating = False
        
        # File tracking for auto-updates
        self.uploaded_file_path = None
        self.uploaded_file_type = None
        
        self.stream_buffer = ""
        self.in_code_block = False
        self.in_code_lang_capture = False
        self.code_lang = ""
        self.current_code_textbox = None
        self.current_code_language = None
        self.last_code_blocks = []  # Store code blocks for applying changes
        
        self.in_bold = False
        self.in_heading = False
        
        # Bottom Frame for controls
        self.control_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.control_frame.grid(row=1, column=0, sticky="ew", padx=20, pady=(5, 20))
        self.control_frame.grid_columnconfigure(0, weight=1)

        # Layout: Input field
        self.input_field = ctk.CTkEntry(self.control_frame, placeholder_text="Ask to code", font=("Inter", 12))
        self.input_field.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.input_field.bind("<Return>", lambda e: self.send_message())

        # Layout: Send Button
        self.send_button = ctk.CTkButton(self.control_frame, text="Send", command=self.send_message, width=100, font=("Inter", 12))
        self.send_button.grid(row=0, column=1, padx=5)

        # Layout: Upload Button
        self.upload_button = ctk.CTkButton(self.control_frame, text="Upload File", command=self.upload_file, width=100, fg_color="gray25", hover_color="gray30", font=("Inter", 12))
        self.upload_button.grid(row=0, column=2, padx=5)

        # Layout: Apply Changes Button (hidden by default)
        self.apply_changes_button = ctk.CTkButton(self.control_frame, text="Apply Changes", command=self.apply_file_changes, width=120, fg_color="#2d5016", hover_color="#3d6b1f", font=("Inter", 12), state="disabled")
        self.apply_changes_button.grid(row=0, column=3, padx=5)

        # Layout: Stop Button
        self.stop_button = ctk.CTkButton(self.control_frame, text="Stop", command=self.stop_generation, width=100, fg_color="red", hover_color="darkred", state="disabled", font=("Inter", 12))
        self.stop_button.grid(row=0, column=4, padx=(5, 0))

        # File info label (shows loaded file)
        self.file_info_label = ctk.CTkLabel(self.control_frame, text="", font=("Inter", 10), text_color="#888888")
        self.file_info_label.grid(row=1, column=0, columnspan=5, sticky="ew", pady=(5, 0))

        self.in_bold = False
        self.in_heading = False

        # Populate conversations list and load the latest on startup
        self.refresh_conversations_list(auto_load_latest=True)

    def refresh_conversations_list(self, auto_load_latest=False):
        """Refresh the conversations list in the sidebar"""
        # Clear existing buttons
        for btn in self.conversation_buttons.values():
            btn.destroy()
        self.conversation_buttons.clear()

        saved_conversations = self.get_saved_conversations()
        
        if not saved_conversations:
            # Show placeholder if no conversations
            placeholder = ctk.CTkLabel(
                self.conversations_scrollable,
                text="No conversations yet",
                font=("Inter", 11),
                text_color="#666666"
            )
            placeholder.grid(row=0, column=0, sticky="ew", padx=5, pady=10)
        else:
            # Create buttons for each conversation
            for idx, filename in enumerate(saved_conversations):
                display_name = self._format_conversation_name(filename)
                
                btn = ctk.CTkButton(
                    self.conversations_scrollable,
                    text=display_name,
                    command=lambda fn=filename: self.load_conversation(fn),
                    font=("Inter", 11),
                    fg_color="#2d2d2d",
                    hover_color="#3d3d3d",
                    text_color="#e0e0e0",
                    height=35,
                    anchor="w"
                )
                btn.grid(row=idx, column=0, sticky="ew", padx=5, pady=5)
                self.conversation_buttons[filename] = btn

            # Optionally load latest conversation (used only on startup)
            if auto_load_latest and saved_conversations:
                self.load_conversation(saved_conversations[0])

    def _insert_chat(self, text):
        if not text: return
        i = 0
        while i < len(text):
            if text[i:i+3] == "###":
                self.in_heading = True
                i += 3
                continue
            elif text[i:i+2] == "##":
                self.in_heading = True
                i += 2
                continue
            elif text[i:i+2] == "# ":
                self.in_heading = True
                i += 2
                continue
            elif text[i:i+2] == "**":
                self.in_bold = not self.in_bold
                i += 2
                continue
                
            next_bold = text.find("**", i)
            next_nl = text.find("\n", i) if self.in_heading else -1
            
            next_idx = len(text)
            if next_bold != -1: next_idx = min(next_idx, next_bold)
            if next_nl != -1: next_idx = min(next_idx, next_nl)
            
            if next_idx == i:
                if self.in_heading and text[i] == "\n":
                    self.in_heading = False
                    self.chat_display.insert("end", "\n")
                    i += 1
                else:
                    self.chat_display.insert("end", text[i])
                    i += 1
                continue
                
            chunk = text[i:next_idx]
            tags = []
            if self.in_bold: tags.append("bold")
            if self.in_heading: tags.append("heading")
            self.chat_display.insert("end", chunk, tags)
            i = next_idx

    def _create_code_block(self, language=""):
        if not self.chat_display.get("end-2c", "end-1c") == "\n":
            self.chat_display.insert("end", "\n")

        frame = ctk.CTkFrame(self.chat_display._textbox, fg_color="#1e1e1e", corner_radius=8)

        header = ctk.CTkFrame(frame, fg_color="#2d2d2d", corner_radius=8, height=30)
        header.pack(fill="x", padx=1, pady=1)
        header.pack_propagate(False)

        lang_label = ctk.CTkLabel(header, text=language.upper() if language else "CODE", font=("Inter", 12, "bold"), text_color="#a0a0a0")
        lang_label.pack(side="left", padx=10)

        textbox = ctk.CTkTextbox(frame, font=("Consolas", 13), fg_color="#1e1e1e", text_color="#d4d4d4", wrap="none", height=30)
        textbox.pack(fill="both", expand=True, padx=5, pady=5, side="left")

        def copy_code(tb=textbox):
            self.clipboard_clear()
            self.clipboard_append(tb.get("1.0", "end-1c"))
            copy_btn.configure(text="Copied!")
            self.after(2000, lambda: copy_btn.configure(text="Copy"))

        copy_btn = ctk.CTkButton(header, text="Copy", width=50, height=24, font=("Inter", 11), fg_color="#3d3d3d", hover_color="#4d4d4d", command=copy_code)
        copy_btn.pack(side="right", padx=5)

        textbox._textbox.tag_configure("keyword", foreground="#569cd6")
        textbox._textbox.tag_configure("string", foreground="#ce9178")
        textbox._textbox.tag_configure("comment", foreground="#6a9955")
        textbox._textbox.tag_configure("tag", foreground="#569cd6")
        textbox._textbox.tag_configure("attr", foreground="#9cdcfe")

        # Embed in the underlying tk.Text widget (fixes CTkTextbox embedding restriction)
        self.chat_display._textbox.window_create("end", window=frame, stretch=1)
        self.chat_display._textbox.insert("end", "\n")

        def _sync_width(event=None):
            chat_width = self.chat_display._textbox.winfo_width()
            if chat_width > 50:
                # Make code blocks narrower: more aggressive padding reductions
                available_width = chat_width - 120  # Reduced further
                frame.configure(width=available_width)
                # Textbox width with more space for scrollbar and margins
                textbox.configure(width=available_width - 50)

        # Bind resize to keep it in sync
        self.chat_display._textbox.bind("<Configure>", lambda e: _sync_width(e), add="+")

        # Force width immediately — after_idle waits for layout to settle
        self.after_idle(_sync_width)
        self.after(100, _sync_width)   # second pass catches any late layout pass

        self.current_code_textbox = textbox
        self.code_lang = language

    def _insert_code(self, text):
        if not text or not self.current_code_textbox: return
        self.current_code_textbox.insert("end", text)
        
        lines = int(self.current_code_textbox.index("end-1c").split('.')[0])
        new_height = min(lines * 20 + 10, 400)
        self.current_code_textbox.configure(height=new_height)
        self.current_code_textbox.see("end")

    def _append_role_block(self, role, content="", add_trailing_newline=True):
        """Append a clearly separated role block to the chat display."""
        self.chat_display.configure(state="normal")
        if self.chat_display.index("end-1c") != "1.0":
            self.chat_display.insert("end", "\n")

        divider = "─" * 56
        self.chat_display.insert("end", f"{divider}\n{role}\n{divider}\n")
        if content:
            self.chat_display.insert("end", content)
        if add_trailing_newline:
            self.chat_display.insert("end", "\n")

        self.chat_display.configure(state="disabled")
        self.chat_display.see("end")

    def _append_system_message(self, content):
        self._append_role_block("System", content)

    def _apply_syntax_highlighting(self):
        if not self.current_code_textbox: return
        textbox = self.current_code_textbox
        content = textbox.get("1.0", "end-1c")
        lang = self.code_lang.lower()
        
        for tag in ["keyword", "string", "comment", "tag", "attr"]:
            textbox._textbox.tag_remove(tag, "1.0", "end")
            
        if lang in ["python", "py"]:
            keywords = r'\b(def|class|import|from|return|if|elif|else|for|while|try|except|with|as|pass|break|continue|True|False|None|and|or|not|in|is|lambda)\b'
            strings = r'(".*?"|\'.*?\')'
            comments = r'(#.*)'
            
            for match in re.finditer(keywords, content):
                textbox._textbox.tag_add("keyword", f"1.0+{match.start()}c", f"1.0+{match.end()}c")
            for match in re.finditer(strings, content):
                textbox._textbox.tag_add("string", f"1.0+{match.start()}c", f"1.0+{match.end()}c")
            for match in re.finditer(comments, content):
                textbox._textbox.tag_add("comment", f"1.0+{match.start()}c", f"1.0+{match.end()}c")
                
        elif lang in ["html", "xml"]:
            tags = r'(</?[a-zA-Z0-9\-]+)'
            attrs = r'([a-zA-Z\-]+)='
            strings = r'(".*?"|\'.*?\')'
            
            for match in re.finditer(tags, content):
                textbox._textbox.tag_add("tag", f"1.0+{match.start()}c", f"1.0+{match.end()}c")
            for match in re.finditer(attrs, content):
                textbox._textbox.tag_add("attr", f"1.0+{match.start()}c", f"1.0+{match.end()}c")
            for match in re.finditer(strings, content):
                textbox._textbox.tag_add("string", f"1.0+{match.start()}c", f"1.0+{match.end()}c")

    def append_text(self, new_text):
        self.stream_buffer += new_text
        self.chat_display.configure(state="normal")
        
        while True:
            if not self.in_code_block:
                next_code = self.stream_buffer.find("```")
                if next_code == -1:
                    if len(self.stream_buffer) > 2:
                        safe_text = self.stream_buffer[:-2]
                        self._insert_chat(safe_text)
                        self.stream_buffer = self.stream_buffer[-2:]
                    break
                else:
                    self._insert_chat(self.stream_buffer[:next_code])
                    self.in_code_block = True
                    self.in_code_lang_capture = True
                    self.code_lang = ""
                    self.stream_buffer = self.stream_buffer[next_code + 3:]
            else:
                if self.in_code_lang_capture:
                    next_nl = self.stream_buffer.find("\n")
                    if next_nl == -1:
                        break 
                    else:
                        self.code_lang = self.stream_buffer[:next_nl].strip()
                        self.in_code_lang_capture = False
                        self._create_code_block(self.code_lang)
                        self.stream_buffer = self.stream_buffer[next_nl + 1:]
                        continue
                
                next_code = self.stream_buffer.find("```")
                if next_code == -1:
                    if len(self.stream_buffer) > 2:
                        safe_text = self.stream_buffer[:-2]
                        self._insert_code(safe_text)
                        self.stream_buffer = self.stream_buffer[-2:]
                    break
                else:
                    final_code = self.stream_buffer[:next_code]
                    self._insert_code(final_code)
                    self.in_code_block = False
                    self._apply_syntax_highlighting()
                    # Capture full code block content from the textbox
                    if self.current_code_textbox:
                        captured = self.current_code_textbox.get("1.0", "end-1c").strip()
                        if captured:
                            self.last_code_blocks.append(captured)
                    self.stream_buffer = self.stream_buffer[next_code + 3:]

        self.chat_display.configure(state="disabled")
        self.chat_display.see("end")

    def flush_stream_buffer(self):
        self.chat_display.configure(state="normal")
        if self.stream_buffer:
            if self.in_code_block:
                if self.in_code_lang_capture:
                     self.code_lang = self.stream_buffer.strip()
                     self._create_code_block(self.code_lang)
                     self.in_code_lang_capture = False
                else:
                     self._insert_code(self.stream_buffer)
                     self._apply_syntax_highlighting()
            else:
                self._insert_chat(self.stream_buffer)
            self.stream_buffer = ""
            self.in_code_block = False
        self.chat_display.configure(state="disabled")
        self.chat_display.see("end")

    def upload_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("Documents", "*.pdf *.txt *.py *.html"), ("All Files", "*.*")])
        if not file_path:
            return
        
        try:
            self._append_system_message(f"Reading {file_path}...")
            
            # Track file for auto-update if it's Python or HTML
            file_ext = Path(file_path).suffix.lower()
            if file_ext in ['.py', '.html']:
                self.uploaded_file_path = file_path
                self.uploaded_file_type = file_ext
                self.apply_changes_button.configure(state="normal")
            else:
                self.uploaded_file_path = None
                self.uploaded_file_type = None
                self.apply_changes_button.configure(state="disabled")
            
            # Update file info label
            self._update_file_info_label()
            
            if file_path.lower().endswith(".pdf"):
                reader = pypdf.PdfReader(file_path)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
            else:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            
            self.file_context = f"\n[Context from file {file_path}]:\n{text}\n"
            self._append_system_message("File context loaded successfully.")
        except Exception as e:
            self._append_system_message(f"Error: {e}")

    def _update_file_info_label(self):
        """Update the file info label showing loaded file"""
        if self.uploaded_file_path:
            filename = Path(self.uploaded_file_path).name
            self.file_info_label.configure(text=f"📁 Editing: {filename}")
        else:
            self.file_info_label.configure(text="")

    def extract_code_blocks(self):
        """Return tracked code blocks captured during streaming."""
        return list(self.last_code_blocks)

    def apply_file_changes(self):
        """Apply extracted code changes to the uploaded file"""
        if not self.uploaded_file_path or not self.uploaded_file_type:
            self._append_system_message("No editable file loaded.")
            return
        
        try:
            code_blocks = self.extract_code_blocks()
            
            if not code_blocks:
                self._append_system_message("No code blocks found in conversation.")
                return
            
            # Take the most recent complete code block
            latest_code = code_blocks[-1]
            
            # Create backup
            backup_path = Path(self.uploaded_file_path).with_suffix(f'.bak{Path(self.uploaded_file_path).suffix}')
            with open(self.uploaded_file_path, 'r', encoding='utf-8') as f:
                original_content = f.read()
            with open(backup_path, 'w', encoding='utf-8') as f:
                f.write(original_content)
            
            # Apply changes
            with open(self.uploaded_file_path, 'w', encoding='utf-8') as f:
                f.write(latest_code)
            
            self._append_system_message(f"Successfully updated {Path(self.uploaded_file_path).name}.")
            self._append_system_message(f"Backup saved as {backup_path.name}.")
            
        except Exception as e:
            self._append_system_message(f"Error: Failed to apply changes - {e}")

    def get_saved_conversations(self):
        """Get list of saved conversation files sorted by modification time (newest first)"""
        if not self.chat_history_dir.exists():
            return []
        conversations = sorted(
            self.chat_history_dir.glob("conversation_*.json"),
            key=lambda f: f.stat().st_mtime,
            reverse=True
        )
        return [f.stem for f in conversations]

    def _extract_first_five_words(self, text):
        """Extract first 5 words from text and sanitize for filename"""
        # Remove file context markers and clean up
        text = text.replace("[Context from file", "").replace("]:", "").strip()
        # Split into words and take first 5
        words = text.split()[:5]
        # Sanitize: remove special characters, keep only alphanumeric and spaces
        sanitized_words = []
        for word in words:
            # Remove special characters
            clean_word = ''.join(c for c in word if c.isalnum() or c in '-_')
            if clean_word:
                sanitized_words.append(clean_word)
        
        # Join and limit length
        combined = '_'.join(sanitized_words)[:50]  # Max 50 chars
        return combined if combined else "conversation"

    def _format_conversation_name(self, filename):
        """Format conversation filename to display name"""
        try:
            # filename format: conversation_word1_word2_..._YYYYMMDD_HHMMSS
            base_name = filename.replace("conversation_", "")
            # Split by last underscore to separate words from timestamp
            parts = base_name.rsplit('_', 2)  # Split from right, max 2 splits
            
            if len(parts) >= 3:
                words_part = '_'.join(parts[:-2])
                date_str = parts[-2]
                time_str = parts[-1]
                
                try:
                    # Try to parse as timestamp
                    dt = datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M%S")
                    # Convert underscores back to spaces for display
                    display_words = words_part.replace('_', ' ')
                    today = datetime.now().date()
                    
                    if dt.date() == today:
                        return f"{display_words} (Today {dt.strftime('%I:%M %p')})"
                    elif dt.date() == today - __import__('datetime').timedelta(days=1):
                        return f"{display_words} (Yesterday {dt.strftime('%I:%M %p')})"
                    else:
                        return f"{display_words} ({dt.strftime('%b %d, %Y %I:%M %p')})"
                except:
                    return base_name.replace('_', ' ')
            else:
                return base_name.replace('_', ' ')
        except:
            return filename

    def save_conversation(self, filename=None, message_preview=None):
        """Save current conversation to JSON file"""
        if not filename:
            # Generate filename from first user message
            if message_preview:
                base_name = self._extract_first_five_words(message_preview)
            else:
                # Try to get from history
                base_name = None
                for msg in history:
                    if msg["role"] == "user":
                        base_name = self._extract_first_five_words(msg["content"])
                        break
                
                if not base_name:
                    base_name = "conversation"
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"conversation_{base_name}_{timestamp}"
        
        filepath = self.chat_history_dir / f"{filename}.json"
        
        # Save conversation history
        conv_data = {
            "timestamp": datetime.now().isoformat(),
            "messages": history
        }
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(conv_data, f, indent=2, ensure_ascii=False)
            self.current_conversation = filename
            self.conversation_file = filepath
            return filename
        except Exception as e:
            print(f"Error saving conversation: {e}")
            return None

    def load_conversation(self, filename):
        """Load a conversation from JSON file and display it"""
        global history
        filepath = self.chat_history_dir / f"{filename}.json"
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                conv_data = json.load(f)
            
            # Update history
            history = conv_data.get("messages", [{"role": "system", "content": "You are a professional coder and security expert."}])
            
            # Clear and reload chat display
            self.chat_display.configure(state="normal")
            self.chat_display.delete("1.0", "end")
            self.chat_display.configure(state="disabled")
            
            # Reset stream buffer and states
            self.stream_buffer = ""
            self.in_code_block = False
            self.in_code_lang_capture = False
            self.code_lang = ""
            self.current_code_textbox = None
            self.in_bold = False
            self.in_heading = False
            
            # Display conversation
            for msg in history:
                if msg["role"] == "system":
                    self._append_role_block("System", msg["content"])
                elif msg["role"] == "user":
                    self._append_role_block("User", msg["content"])
                elif msg["role"] == "assistant":
                    self._append_role_block("Assistant")
                    self.append_text(msg["content"])
                    self.flush_stream_buffer()
            
            self.current_conversation = filename
            self.conversation_file = filepath
        except Exception as e:
            print(f"Error loading conversation: {e}")

    def load_conversation_from_dropdown(self, choice):
        """Load conversation from dropdown selection"""
        # Convert display name back to filename
        saved_conversations = self.get_saved_conversations()
        for filename in saved_conversations:
            if self._format_conversation_name(filename) == choice:
                self.load_conversation(filename)
                return
    
    def new_chat(self):
        """Start a new conversation"""
        global history
        
        # Save current conversation if it has content
        if len(history) > 1:  # More than just system message
            self.save_conversation()
        
        # Reset history to system message only
        history = [{"role": "system", "content": "You are a professional coder and security expert."}]
        
        # Clear display
        self.chat_display.configure(state="normal")
        self.chat_display.delete("1.0", "end")
        self.chat_display.configure(state="disabled")
        
        # Reset stream buffer and states
        self.stream_buffer = ""
        self.in_code_block = False
        self.in_code_lang_capture = False
        self.code_lang = ""
        self.current_code_textbox = None
        self.in_bold = False
        self.in_heading = False
        self.file_context = ""
        
        # Reset file tracking
        self.uploaded_file_path = None
        self.uploaded_file_type = None
        self.apply_changes_button.configure(state="disabled")
        self._update_file_info_label()
        
        # Reset current conversation
        self.current_conversation = None
        self.conversation_file = None
        
        # Refresh conversations list in sidebar
        self.refresh_conversations_list()

    def send_message(self):
        user_text = self.input_field.get()
        if not user_text and not self.file_context: return
        
        # Combine user text with file context if available
        content_to_send = user_text
        if self.file_context:
            content_to_send = self.file_context + "\n" + user_text
            self.file_context = "" # Clear after adding to history
        
        self._append_role_block("User", user_text)
        self._append_role_block("Assistant")
        self.last_code_blocks = []  # Reset tracked code blocks for this response
        self.input_field.delete(0, "end")
        history.append({"role": "user", "content": content_to_send})
        
        # Auto-save conversation (create new one if needed)
        if not self.current_conversation:
            self.save_conversation(message_preview=user_text)
            self.refresh_conversations_list()
        else:
            self.save_conversation(self.current_conversation)
        
        # Update button states
        self.generating = True
        self.send_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        
        # Start threading to prevent GUI freeze
        thread = Thread(target=self.generate_response)
        thread.start()

    def stop_generation(self):
        self.generating = False
        self.stop_button.configure(state="disabled")

    def generate_response(self):
        text = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        stopping_criteria = StoppingCriteriaList([StopGenerationCriteria(self)])

        generation_kwargs = dict(**inputs, streamer=streamer, past_key_values=kv_cache, 
                                 use_cache=True, max_new_tokens=1024, temperature=0.7,
                                 stopping_criteria=stopping_criteria)
        
        # Run generation
        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()

        full_response = ""
        for new_text in streamer:
            if not self.generating:
                # Reset any partial code block state before flushing
                self.in_code_block = False
                self.in_code_lang_capture = False
                self.code_lang = ""
                self.stream_buffer = ""
                self._append_system_message("Generation stopped by user.")
                break
            
            self.append_text(new_text)
            full_response += new_text
            
        self.flush_stream_buffer()
        
        history.append({"role": "assistant", "content": full_response})
        
        # Auto-save conversation after response
        if self.current_conversation:
            self.save_conversation(self.current_conversation)
        else:
            self.save_conversation()
            self.refresh_conversations_list()
        
        # Reset button states
        self.generating = False
        self.send_button.configure(state="normal")
        self.stop_button.configure(state="disabled")

if __name__ == "__main__":
    app = ChatApp()
    app.mainloop()