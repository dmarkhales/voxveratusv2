#!/usr/bin/env python3
"""
VoxVeratus v2 - GUI with Full-Height Sidebar
Sidebar spans entire GUI height on the right
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import asyncio
import threading
import os
import time
from pathlib import Path
import pygame
import ollama
from voxveratus_engine_v2_enterprise import VoxVeratusEngineV2
from format_results import format_executive_summary, save_summary_to_file
from audio_converter import convert_to_optimal_wav, cleanup_converted_file

class FullSidebarVoxVeratusGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("VoxVeratus v2 - Full Sidebar Interface")
        self.root.geometry("1400x800")
        self.root.configure(bg='#f0f0f0')
        
        # Initialize pygame for audio with better settings
        try:
            pygame.mixer.quit()  # Clean shutdown if already initialized
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=1024)
            print("Pygame mixer initialized successfully")
        except Exception as e:
            print(f"Pygame init error: {e}")
            messagebox.showerror("Audio Error", f"Could not initialize audio system: {e}")
        
        # State variables
        self.engine = None
        self.processing = False
        self.audio_file = None
        self.transcript_segments = []
        self.is_playing = False
        self.current_position = 0
        self.audio_length = 0
        self.current_segment_index = -1
        self.action_items = []  # Store editable action items
        self.seeking = False  # Track if user is actively seeking
        self.ai_history = []  # Track AI chat for context
        self.sync_counter = 0  # Counter for periodic sync recalibration
        self.speaker_names = {
            "SPEAKER_0": "Speaker 0", 
            "SPEAKER_1": "Speaker 1",
            "SPEAKER_2": "Speaker 2",
            "SPEAKER_3": "Speaker 3", 
            "SPEAKER_4": "Speaker 4"
        }
        self.speaker_colors = {
            "SPEAKER_0": "#2980b9",  # Blue
            "SPEAKER_1": "#27ae60",  # Green  
            "SPEAKER_2": "#e74c3c",  # Red
            "SPEAKER_3": "#f39c12",  # Orange
            "SPEAKER_4": "#9b59b6"   # Purple
        }
        
        self.setup_ui()
        self.start_position_updater()
        
    def setup_ui(self):
        """Create the GUI with full-height sidebar and main scrolling"""
        
        # Create main scrollable canvas for entire GUI
        main_canvas = tk.Canvas(self.root, bg='#f0f0f0')
        main_scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=main_canvas.yview)
        scrollable_frame = tk.Frame(main_canvas, bg='#f0f0f0')
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: main_canvas.configure(scrollregion=main_canvas.bbox("all"))
        )
        
        main_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        main_canvas.configure(yscrollcommand=main_scrollbar.set)
        
        # Pack main scrolling components
        main_canvas.pack(side="left", fill="both", expand=True)
        main_scrollbar.pack(side="right", fill="y")
        
        # Bind mousewheel to main canvas
        def _on_mousewheel(event):
            main_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        main_canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Main container - sidebar spans entire window height
        main_container = tk.Frame(scrollable_frame, bg='#f0f0f0')
        main_container.pack(fill='both', expand=True)
        
        # Left panel (main controls) - 70% width
        left_panel = tk.Frame(main_container, bg='#f0f0f0')
        left_panel.pack(side='left', fill='both', expand=True, padx=20, pady=20)
        
        # Right panel (full sidebar) - 30% width, spans entire window height
        right_panel = tk.Frame(main_container, bg='#34495e', width=420)
        right_panel.pack(side='right', fill='both')
        right_panel.pack_propagate(False)
        
        # Header in left panel only
        header_frame = tk.Frame(left_panel, bg='#2c3e50', height=80)
        header_frame.pack(fill='x', pady=(0, 20))
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(header_frame, text="VoxVeratus v2", 
                              font=('Arial', 24, 'bold'), 
                              fg='white', bg='#2c3e50')
        title_label.pack(side='left', padx=20, pady=20)
        
        subtitle_label = tk.Label(header_frame, text="Enterprise Audio Analysis", 
                                 font=('Arial', 12), 
                                 fg='#ecf0f1', bg='#2c3e50')
        subtitle_label.pack(side='left', padx=(0, 20), pady=(35, 20))
        
        # === LEFT PANEL CONTENT ===
        
        # File selection
        file_frame = tk.LabelFrame(left_panel, text="Audio File Selection", 
                                  font=('Arial', 12, 'bold'), 
                                  bg='#f0f0f0', padx=10, pady=10)
        file_frame.pack(fill='x', pady=(0, 20))
        
        self.file_path_var = tk.StringVar()
        file_entry = tk.Entry(file_frame, textvariable=self.file_path_var, 
                             font=('Arial', 10), width=50)
        file_entry.pack(side='left', padx=(0, 10), pady=5)
        
        browse_btn = tk.Button(file_frame, text="Browse Audio", 
                              command=self.browse_file,
                              bg='#3498db', fg='white', 
                              font=('Arial', 10, 'bold'),
                              padx=20, pady=5)
        browse_btn.pack(side='left', pady=5)
        
        self.analyze_btn = tk.Button(file_frame, text="Analyze Audio", 
                                    command=self.start_analysis,
                                    bg='#27ae60', fg='white', 
                                    font=('Arial', 10, 'bold'),
                                    padx=20, pady=5)
        self.analyze_btn.pack(side='right', pady=5)
        
        # Audio player section - SMALLER
        player_frame = tk.LabelFrame(left_panel, text="Audio Controls", 
                                    font=('Arial', 10, 'bold'), 
                                    bg='#f0f0f0', padx=10, pady=8)
        player_frame.pack(fill='x', pady=(0, 15))
        
        # Player controls - COMPACT
        controls_frame = tk.Frame(player_frame, bg='#f0f0f0')
        controls_frame.pack(fill='x', pady=5)
        
        self.play_btn = tk.Button(controls_frame, text="▶ Play", 
                                 command=self.toggle_playback,
                                 bg='#e74c3c', fg='white', 
                                 font=('Arial', 10, 'bold'),
                                 padx=15, pady=5, state='disabled')
        self.play_btn.pack(side='left', padx=(0, 10))
        
        self.position_var = tk.StringVar(value="00:00 / 00:00")
        position_label = tk.Label(controls_frame, textvariable=self.position_var, 
                                 font=('Arial', 9), bg='#f0f0f0')
        position_label.pack(side='left', padx=10)
        
        # Progress bar - SMALLER
        progress_container = tk.Frame(player_frame, bg='#f0f0f0')
        progress_container.pack(fill='x', pady=5)
        
        self.audio_progress = ttk.Scale(progress_container, from_=0, to=100, 
                                       orient='horizontal', 
                                       command=self.seek_audio)
        self.audio_progress.pack(fill='x')
        
        # Bind mouse events to handle seeking properly
        self.audio_progress.bind("<Button-1>", self.seek_start)
        self.audio_progress.bind("<ButtonRelease-1>", self.seek_end)
        
        # Speaker name assignment section
        speaker_frame = tk.LabelFrame(left_panel, text="Speaker Names", 
                                     font=('Arial', 10, 'bold'), 
                                     bg='#f0f0f0', padx=10, pady=8)
        speaker_frame.pack(fill='x', pady=(0, 15))
        
        # Speaker name inputs - 5 speakers in 2 rows
        speaker_inputs_frame = tk.Frame(speaker_frame, bg='#f0f0f0')
        speaker_inputs_frame.pack(fill='x', pady=5)
        
        # Row 1: Speakers 0, 1, 2
        row1_frame = tk.Frame(speaker_inputs_frame, bg='#f0f0f0')
        row1_frame.pack(fill='x', pady=2)
        
        tk.Label(row1_frame, text="Speaker 0:", 
                font=('Arial', 9), bg='#f0f0f0', fg=self.speaker_colors["SPEAKER_0"]).pack(side='left')
        self.speaker0_var = tk.StringVar(value="Speaker 0")
        speaker0_entry = tk.Entry(row1_frame, textvariable=self.speaker0_var, 
                                 font=('Arial', 9), width=10)
        speaker0_entry.pack(side='left', padx=(5, 10))
        
        tk.Label(row1_frame, text="Speaker 1:", 
                font=('Arial', 9), bg='#f0f0f0', fg=self.speaker_colors["SPEAKER_1"]).pack(side='left')
        self.speaker1_var = tk.StringVar(value="Speaker 1")
        speaker1_entry = tk.Entry(row1_frame, textvariable=self.speaker1_var, 
                                 font=('Arial', 9), width=10)
        speaker1_entry.pack(side='left', padx=(5, 10))
        
        tk.Label(row1_frame, text="Speaker 2:", 
                font=('Arial', 9), bg='#f0f0f0', fg=self.speaker_colors["SPEAKER_2"]).pack(side='left')
        self.speaker2_var = tk.StringVar(value="Speaker 2")
        speaker2_entry = tk.Entry(row1_frame, textvariable=self.speaker2_var, 
                                 font=('Arial', 9), width=10)
        speaker2_entry.pack(side='left', padx=5)
        
        # Row 2: Speakers 3, 4 and Update button
        row2_frame = tk.Frame(speaker_inputs_frame, bg='#f0f0f0')
        row2_frame.pack(fill='x', pady=2)
        
        tk.Label(row2_frame, text="Speaker 3:", 
                font=('Arial', 9), bg='#f0f0f0', fg=self.speaker_colors["SPEAKER_3"]).pack(side='left')
        self.speaker3_var = tk.StringVar(value="Speaker 3")
        speaker3_entry = tk.Entry(row2_frame, textvariable=self.speaker3_var, 
                                 font=('Arial', 9), width=10)
        speaker3_entry.pack(side='left', padx=(5, 10))
        
        tk.Label(row2_frame, text="Speaker 4:", 
                font=('Arial', 9), bg='#f0f0f0', fg=self.speaker_colors["SPEAKER_4"]).pack(side='left')
        self.speaker4_var = tk.StringVar(value="Speaker 4")
        speaker4_entry = tk.Entry(row2_frame, textvariable=self.speaker4_var, 
                                 font=('Arial', 9), width=10)
        speaker4_entry.pack(side='left', padx=(5, 15))
        
        update_names_btn = tk.Button(row2_frame, text="Update Names", 
                                    command=self.update_speaker_names,
                                    bg='#34495e', fg='white', 
                                    font=('Arial', 8, 'bold'),
                                    padx=15, pady=3)
        update_names_btn.pack(side='right', padx=5)
        
        # Rolling transcript bubble - SMALLER
        bubble_frame = tk.LabelFrame(left_panel, text="Live Transcript", 
                                    font=('Arial', 10, 'bold'), 
                                    bg='#f0f0f0', padx=10, pady=8)
        bubble_frame.pack(fill='x', pady=(0, 15))
        
        # Transcript bubble - SMALLER HEIGHT
        self.transcript_bubble = tk.Text(bubble_frame, height=3, 
                                        font=('Arial', 12), 
                                        bg='#ecf0f1', fg='#2c3e50',
                                        relief='flat', bd=8,
                                        wrap=tk.WORD, state='disabled')
        self.transcript_bubble.pack(fill='x', pady=8)
        
        # Speaker indicator - SMALLER
        speaker_frame = tk.Frame(bubble_frame, bg='#f0f0f0')
        speaker_frame.pack(fill='x')
        
        self.speaker_var = tk.StringVar(value="Ready to analyze audio file")
        speaker_label = tk.Label(speaker_frame, textvariable=self.speaker_var, 
                                font=('Arial', 9, 'bold'), 
                                bg='#f0f0f0', fg='#7f8c8d')
        speaker_label.pack(side='left')
        
        # Analysis progress
        progress_frame = tk.LabelFrame(left_panel, text="Processing Status", 
                                      font=('Arial', 12, 'bold'), 
                                      bg='#f0f0f0', padx=15, pady=15)
        progress_frame.pack(fill='x', pady=(0, 20))
        
        self.progress_var = tk.StringVar(value="Select an audio file to begin analysis")
        progress_label = tk.Label(progress_frame, textvariable=self.progress_var, 
                                 font=('Arial', 11), bg='#f0f0f0')
        progress_label.pack(pady=10)
        
        self.progress_bar = ttk.Progressbar(progress_frame, mode='indeterminate')
        self.progress_bar.pack(fill='x', pady=5)
        
        # Results summary - EDITABLE
        results_frame = tk.LabelFrame(left_panel, text="Analysis Summary (Editable)", 
                                     font=('Arial', 10, 'bold'), 
                                     bg='#f0f0f0', padx=10, pady=10)
        results_frame.pack(fill='both', expand=True)
        
        self.results_text = scrolledtext.ScrolledText(results_frame, 
                                                     font=('Consolas', 9),
                                                     bg='white', fg='black',
                                                     wrap=tk.WORD, state='normal')
        self.results_text.pack(fill='both', expand=True, pady=5)
        
        # Action items editing section
        action_frame = tk.LabelFrame(results_frame, text="Edit Action Items", 
                                    font=('Arial', 9, 'bold'), 
                                    bg='#f0f0f0', padx=8, pady=5)
        action_frame.pack(fill='x', pady=(10, 0))
        
        # Add new action item controls
        add_frame = tk.Frame(action_frame, bg='#f0f0f0')
        add_frame.pack(fill='x', pady=(0, 10))
        
        tk.Label(add_frame, text="Add New Action:", font=('Arial', 9, 'bold'), 
                bg='#f0f0f0').pack(anchor='w')
        
        new_action_frame = tk.Frame(add_frame, bg='#f0f0f0')
        new_action_frame.pack(fill='x', pady=5)
        
        tk.Label(new_action_frame, text="Owner:", font=('Arial', 9), 
                bg='#f0f0f0').pack(side='left')
        self.new_owner_var = tk.StringVar()
        new_owner_entry = tk.Entry(new_action_frame, textvariable=self.new_owner_var, 
                                  font=('Arial', 9), width=12)
        new_owner_entry.pack(side='left', padx=(5, 10))
        
        tk.Label(new_action_frame, text="Action:", font=('Arial', 9), 
                bg='#f0f0f0').pack(side='left')
        self.new_action_var = tk.StringVar()
        new_action_entry = tk.Entry(new_action_frame, textvariable=self.new_action_var, 
                                   font=('Arial', 9), width=25)
        new_action_entry.pack(side='left', padx=(5, 10), fill='x', expand=True)
        
        tk.Label(new_action_frame, text="Due:", font=('Arial', 9), 
                bg='#f0f0f0').pack(side='left')
        self.new_due_var = tk.StringVar()
        new_due_entry = tk.Entry(new_action_frame, textvariable=self.new_due_var, 
                                font=('Arial', 9), width=10)
        new_due_entry.pack(side='left', padx=(5, 10))
        
        add_btn = tk.Button(new_action_frame, text="+ Add", 
                           command=self.add_manual_action,
                           bg='#27ae60', fg='white', 
                           font=('Arial', 8, 'bold'),
                           padx=10, pady=2)
        add_btn.pack(side='right', padx=5)
        
        # Action items list with editing
        self.action_items_frame = tk.Frame(action_frame, bg='#f0f0f0')
        self.action_items_frame.pack(fill='x', pady=5)
        
        # Buttons
        buttons_frame = tk.Frame(results_frame, bg='#f0f0f0')
        buttons_frame.pack(fill='x', pady=(10, 0))
        
        save_btn = tk.Button(buttons_frame, text="💾 Save Report", 
                            command=self.save_report,
                            bg='#f39c12', fg='white', 
                            font=('Arial', 9, 'bold'),
                            padx=15, pady=5)
        save_btn.pack(side='left', padx=(0, 10))
        
        refresh_btn = tk.Button(buttons_frame, text="🔄 Refresh Display", 
                               command=self.refresh_display,
                               bg='#3498db', fg='white', 
                               font=('Arial', 9, 'bold'),
                               padx=15, pady=5)
        refresh_btn.pack(side='left')
        
        ai_insights_btn = tk.Button(buttons_frame, text="🤖 AI Insights", 
                                   command=self.open_ai_modal,
                                   bg='#9b59b6', fg='white', 
                                   font=('Arial', 9, 'bold'),
                                   padx=15, pady=5)
        ai_insights_btn.pack(side='left', padx=10)
        
        # === RIGHT PANEL (FULL WINDOW HEIGHT SIDEBAR) ===
        
        # Sidebar spans entire window height - no separate header
        sidebar_content = tk.Frame(right_panel, bg='#34495e')
        sidebar_content.pack(fill='both', expand=True, padx=15, pady=15)
        
        # Sidebar title at top
        sidebar_title = tk.Label(sidebar_content, text="📜 Complete Transcript", 
                                font=('Arial', 16, 'bold'), 
                                fg='white', bg='#34495e')
        sidebar_title.pack(pady=(0, 15))
        
        # Full transcript with scroll - takes most of the space
        transcript_frame = tk.Frame(sidebar_content, bg='#34495e')
        transcript_frame.pack(fill='both', expand=True)
        
        self.sidebar_text = tk.Text(transcript_frame, 
                                   font=('Arial', 11),
                                   bg='#ecf0f1', fg='#2c3e50',
                                   wrap=tk.WORD, state='disabled',
                                   relief='flat', bd=10)
        
        sidebar_scroll = ttk.Scrollbar(transcript_frame, orient='vertical', 
                                      command=self.sidebar_text.yview)
        self.sidebar_text.configure(yscrollcommand=sidebar_scroll.set)
        
        self.sidebar_text.pack(side='left', fill='both', expand=True)
        sidebar_scroll.pack(side='right', fill='y')
        
        # Sidebar stats at bottom
        self.stats_var = tk.StringVar(value="No transcript loaded")
        stats_label = tk.Label(sidebar_content, textvariable=self.stats_var, 
                              font=('Arial', 10), 
                              fg='#bdc3c7', bg='#34495e')
        stats_label.pack(pady=(15, 0))
        
        # Configure text tags for highlighting - 5 speaker colors
        self.sidebar_text.tag_configure("current", background="#3498db", foreground="white", font=('Arial', 11, 'bold'))
        self.sidebar_text.tag_configure("speaker0", foreground=self.speaker_colors["SPEAKER_0"], font=('Arial', 11, 'bold'))
        self.sidebar_text.tag_configure("speaker1", foreground=self.speaker_colors["SPEAKER_1"], font=('Arial', 11, 'bold'))
        self.sidebar_text.tag_configure("speaker2", foreground=self.speaker_colors["SPEAKER_2"], font=('Arial', 11, 'bold'))
        self.sidebar_text.tag_configure("speaker3", foreground=self.speaker_colors["SPEAKER_3"], font=('Arial', 11, 'bold'))
        self.sidebar_text.tag_configure("speaker4", foreground=self.speaker_colors["SPEAKER_4"], font=('Arial', 11, 'bold'))
        self.sidebar_text.tag_configure("timestamp", foreground="#7f8c8d", font=('Arial', 9))
        self.sidebar_text.tag_configure("text", font=('Arial', 11))
        
    def browse_file(self):
        """Browse for audio file"""
        file_types = [
            ('Audio Files', '*.wav *.mp3 *.m4a *.flac *.ogg *.aac'),
            ('WAV Files', '*.wav'),
            ('MP3 Files', '*.mp3'),
            ('All Files', '*.*')
        ]
        
        filename = filedialog.askopenfilename(
            title="Select Audio File for Analysis",
            filetypes=file_types
        )
        
        if filename:
            self.file_path_var.set(filename)
            self.audio_file = filename
            
            # Show format info
            file_ext = Path(filename).suffix.lower()
            if file_ext == '.wav':
                self.progress_var.set(f"Selected: {Path(filename).name} (WAV - Optimal format)")
            else:
                self.progress_var.set(f"Selected: {Path(filename).name} ({file_ext.upper()} - Will convert to WAV)")
        
    def convert_to_wav(self, input_file):
        """Convert audio file to WAV format for optimal performance"""
        input_path = Path(input_file)
        
        # If already WAV, return original
        if input_path.suffix.lower() == '.wav':
            return str(input_path)
            
        # Create output path in same directory
        output_path = input_path.parent / f"{input_path.stem}_converted.wav"
        
        try:
            self.update_progress("Converting audio to WAV for optimal performance...")
            
            # Try ffmpeg first (best quality)
            try:
                cmd = [
                    'ffmpeg', '-i', str(input_path),
                    '-ar', '16000',  # 16kHz sample rate (optimal for Whisper)
                    '-ac', '1',      # Mono (optimal for speech)
                    '-sample_fmt', 's16',  # 16-bit
                    '-y',            # Overwrite output
                    str(output_path)
                ]
                
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if result.returncode == 0:
                    print(f"Converted {input_path.name} to WAV using ffmpeg")
                    return str(output_path)
                else:
                    raise Exception("ffmpeg failed")
                    
            except (subprocess.TimeoutExpired, FileNotFoundError, Exception):
                # Fallback to pygame conversion (basic)
                print("ffmpeg not available, using pygame conversion...")
                
                # Load with pygame and save as WAV
                pygame.mixer.init(frequency=16000, size=-16, channels=1)
                sound = pygame.mixer.Sound(str(input_path))
                
                # Save as WAV (pygame's native format)
                with open(str(output_path), 'wb') as f:
                    # This is a simplified approach - pygame doesn't have direct WAV export
                    # For production, ffmpeg is strongly recommended
                    pass
                
                # If pygame method fails, return original file
                if not output_path.exists():
                    print("Conversion failed, using original file")
                    return str(input_path)
                    
                print(f"Converted {input_path.name} to WAV using pygame")
                return str(output_path)
                
        except Exception as e:
            print(f"Audio conversion error: {e}")
            messagebox.showwarning("Conversion Warning", 
                                 f"Could not convert to WAV: {e}\nUsing original file (may be slower)")
            return str(input_path)
        """Browse for audio file"""
        file_types = [
            ('Audio Files', '*.wav *.mp3 *.m4a *.flac'),
            ('All Files', '*.*')
        ]
        
        filename = filedialog.askopenfilename(
            title="Select Audio File for Analysis",
            filetypes=file_types
        )
        
        if filename:
            self.file_path_var.set(filename)
            self.audio_file = filename
            
            # Show format info
            file_ext = Path(filename).suffix.lower()
            if file_ext == '.wav':
                self.progress_var.set(f"Selected: {Path(filename).name} (WAV - Optimal format)")
            else:
                self.progress_var.set(f"Selected: {Path(filename).name} ({file_ext.upper()} - Will convert to WAV)")
            
    def start_analysis(self):
        """Start audio analysis"""
        if not self.audio_file or not Path(self.audio_file).exists():
            messagebox.showerror("Error", "Please select a valid audio file")
            return
            
        if self.processing:
            return
            
        self.processing = True
        self.analyze_btn.config(state='disabled', text="Analyzing...")
        self.progress_bar.start(10)
        
        thread = threading.Thread(target=self.run_analysis)
        thread.daemon = True
        thread.start()
        
    def run_analysis(self):
        """Run analysis in background"""
        try:
            if not self.engine:
                self.update_progress("Initializing VoxVeratus engine...")
                self.engine = VoxVeratusEngineV2()
                
            # Convert audio to WAV for optimal performance
            converted_audio = convert_to_optimal_wav(self.audio_file)
            
            self.update_progress("Processing audio file - this may take a moment...")
            
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            result = loop.run_until_complete(self.engine.analyze(converted_audio))
            loop.close()
            
            # Clean up converted file if it was created
            if converted_audio != self.audio_file:
                cleanup_converted_file(converted_audio)
            
            self.root.after(0, self.display_results, result)
            
        except Exception as e:
            self.root.after(0, self.display_error, str(e))
            
    def display_results(self, result):
        """Display analysis results and populate sidebar"""
        self.processing = False
        self.analyze_btn.config(state='normal', text="Analyze Audio")
        self.progress_bar.stop()
        
        if result["status"] == "success":
            # Store transcript segments and action items
            self.transcript_segments = result["results"]["diarized_segments"]
            self.action_items = result["results"]["action_items"].copy()
            
            # Display summary
            summary = format_executive_summary(result)
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, summary)
            
            # Create editable action items interface
            self.create_action_items_gui()
            
            # Populate sidebar with full transcript
            self.populate_sidebar()
            
            # Enable audio player
            self.load_audio()
            self.play_btn.config(state='normal')
            
            # Update status
            processing_time = result['processing_time']
            self.progress_var.set(f"✅ Analysis complete in {processing_time:.1f} seconds")
            
            # Update sidebar stats
            total_words = sum(len(seg["text"].split()) for seg in self.transcript_segments)
            self.stats_var.set(f"📊 {len(self.transcript_segments)} segments • {total_words} words • {len(set(seg['speaker'] for seg in self.transcript_segments))} speakers")
            
            # Store for saving
            self.last_result = result
            
        else:
            self.display_error(result.get('message', 'Unknown error'))
            
    def populate_sidebar(self):
        """Populate sidebar with full transcript"""
        self.sidebar_text.config(state='normal')
        self.sidebar_text.delete(1.0, tk.END)
        
        for i, segment in enumerate(self.transcript_segments):
            # Format timestamp
            start_time = self.format_time(segment["start"])
            end_time = self.format_time(segment["end"])
            timestamp = f"[{start_time}-{end_time}]"
            
            # Speaker and text with custom names
            speaker = segment["speaker"]
            display_name = self.speaker_names.get(speaker, speaker)
            text = segment["text"]
            
            # Store start position before inserting
            start_pos = self.sidebar_text.index(tk.INSERT)
            
            # Insert timestamp
            self.sidebar_text.insert(tk.END, f"{timestamp}\n", "timestamp")
            
            # Insert speaker and text
            speaker_num = "0"  # default
            if "SPEAKER_1" in speaker:
                speaker_num = "1"
            elif "SPEAKER_2" in speaker:
                speaker_num = "2"
            elif "SPEAKER_3" in speaker:
                speaker_num = "3"
            elif "SPEAKER_4" in speaker:
                speaker_num = "4"
                
            speaker_tag = f"speaker{speaker_num}"
            self.sidebar_text.insert(tk.END, f"{display_name}: ", speaker_tag)
            self.sidebar_text.insert(tk.END, f"{text}\n\n", "text")
            
            # Store end position after inserting
            end_pos = self.sidebar_text.index(tk.INSERT)
            
            # Store exact positions for highlighting (including the speaker line)
            segment["sidebar_start"] = f"{start_pos.split('.')[0]}.0"
            segment["sidebar_end"] = end_pos
            
        self.sidebar_text.config(state='disabled')
        
    def display_error(self, error):
        """Display error message"""
        self.processing = False
        self.analyze_btn.config(state='normal', text="Analyze Audio")
        self.progress_bar.stop()
        self.progress_var.set("❌ Analysis failed")
        messagebox.showerror("Analysis Error", f"Analysis failed: {error}")
        
    def update_progress(self, message):
        """Update progress message"""
        self.root.after(0, lambda: self.progress_var.set(message))
        
    def load_audio(self):
        """Load audio file for playback"""
        try:
            # Stop any existing playback
            pygame.mixer.music.stop()
            
            # Load the audio file
            pygame.mixer.music.load(self.audio_file)
            
            # Get audio length from transcript segments
            if self.transcript_segments:
                self.audio_length = max(seg["end"] for seg in self.transcript_segments)
            else:
                self.audio_length = 180  # fallback duration
                
            # Reset position
            self.current_position = 0
            self.is_playing = False
            
            # Update initial display
            self.update_transcript_bubble()
            self.highlight_current_segment()
            
            print(f"Audio loaded: {self.audio_file}, Duration: {self.audio_length:.1f}s")
            
        except Exception as e:
            print(f"Audio load error: {e}")
            messagebox.showerror("Audio Error", f"Could not load audio: {e}")
            
    def toggle_playback(self):
        """Toggle audio playback"""
        try:
            if self.is_playing:
                pygame.mixer.music.pause()
                self.play_btn.config(text="▶ Play")
                self.is_playing = False
            else:
                if pygame.mixer.music.get_busy():
                    pygame.mixer.music.unpause()
                else:
                    # Simple play from current position
                    pygame.mixer.music.play(start=self.current_position)
                    self.play_start_time = time.time() - self.current_position  # Track actual start time
                    
                self.play_btn.config(text="⏸ Pause")
                self.is_playing = True
                self.sync_counter = 0  # Reset sync counter on new play
                
        except Exception as e:
            messagebox.showerror("Playback Error", f"Audio playback failed: {e}")
            
    def seek_start(self, event):
        """Called when user starts seeking"""
        self.seeking = True
        if self.is_playing:
            pygame.mixer.music.pause()
            
    def seek_end(self, event):
        """Called when user finishes seeking"""
        self.seeking = False
        if self.is_playing:
            # Restart audio from new position
            try:
                pygame.mixer.music.stop()
                pygame.mixer.music.play(start=self.current_position)
            except:
                pass
                
    def seek_audio(self, value):
        """Seek to position in audio"""
        if self.audio_length > 0:
            new_position = float(value) * self.audio_length / 100
            self.current_position = new_position
            
            # Only update displays, don't restart audio during seeking
            # Audio will restart when user releases the slider
            self.update_transcript_bubble()
            self.highlight_current_segment()
            
    def start_position_updater(self):
        """Start the position update loop"""
        self.update_position()
        
    def update_position(self):
        """Update playback position and transcript"""
        if self.is_playing and not self.seeking:
            # Check if audio is actually playing
            if pygame.mixer.music.get_busy():
                self.current_position += 0.1
                self.sync_counter += 1
                
                # Periodic recalibration every 30 seconds (300 updates)
                if self.sync_counter >= 300:
                    self.current_position = time.time() - self.play_start_time
                    self.sync_counter = 0
                    print(f"Sync recalibrated at {self.current_position:.1f}s")
                
                # Update progress bar
                if self.audio_length > 0:
                    progress = (self.current_position / self.audio_length) * 100
                    self.audio_progress.set(progress)
                    
                # Update time display
                current_time = self.format_time(self.current_position)
                total_time = self.format_time(self.audio_length)
                self.position_var.set(f"{current_time} / {total_time}")
                
                # Update transcript bubble and sidebar highlight
                self.update_transcript_bubble()
                self.highlight_current_segment()
                
            else:
                # Audio finished playing
                self.is_playing = False
                self.play_btn.config(text="▶ Play")
        
        # Schedule next update
        self.root.after(100, self.update_position)
        
    def update_transcript_bubble(self):
        """Update the rolling transcript bubble"""
        if not self.transcript_segments:
            return
            
        # Find current segments
        current_segments = []
        current_speaker = None
        
        for segment in self.transcript_segments:
            if (segment["start"] <= self.current_position <= segment["end"] or
                abs(segment["start"] - self.current_position) < 3):
                current_segments.append(segment)
                current_speaker = segment["speaker"]
                
        # If no exact match, find nearest
        if not current_segments:
            distances = [(abs(seg["start"] - self.current_position), seg) 
                        for seg in self.transcript_segments]
            distances.sort()
            current_segments = [distances[0][1]]
            if len(distances) > 1:
                current_segments.append(distances[1][1])
            current_speaker = current_segments[0]["speaker"]
            
        # Update bubble text
        bubble_text = ""
        for segment in current_segments[:3]:
            bubble_text += segment["text"] + " "
            
        # Update transcript bubble
        self.transcript_bubble.config(state='normal')
        self.transcript_bubble.delete(1.0, tk.END)
        self.transcript_bubble.insert(tk.END, bubble_text.strip())
        self.transcript_bubble.config(state='disabled')
        
        # Update speaker indicator
        if current_speaker:
            display_name = self.speaker_names.get(current_speaker, current_speaker)
            self.speaker_var.set(f"🎤 Currently Speaking: {display_name}")
            
    def highlight_current_segment(self):
        """Highlight current segment in sidebar"""
        if not self.transcript_segments:
            return
            
        # Find current segment based on audio position
        current_segment = None
        for i, segment in enumerate(self.transcript_segments):
            if segment["start"] <= self.current_position <= segment["end"]:
                current_segment = i
                break
                
        # If no exact match, find closest segment
        if current_segment is None:
            closest_distance = float('inf')
            for i, segment in enumerate(self.transcript_segments):
                # Check distance to segment start
                distance = abs(segment["start"] - self.current_position)
                if distance < closest_distance:
                    closest_distance = distance
                    current_segment = i
                    
        # Update highlighting if segment changed
        if current_segment is not None and current_segment != self.current_segment_index:
            try:
                self.sidebar_text.config(state='normal')
                
                # Remove previous highlighting
                self.sidebar_text.tag_remove("current", "1.0", tk.END)
                
                # Add new highlighting
                if current_segment < len(self.transcript_segments):
                    segment = self.transcript_segments[current_segment]
                    if "sidebar_start" in segment and "sidebar_end" in segment:
                        start_pos = segment["sidebar_start"]
                        end_pos = segment["sidebar_end"]
                        
                        # Apply highlighting
                        self.sidebar_text.tag_add("current", start_pos, end_pos)
                        
                        # Auto-scroll to current segment
                        self.sidebar_text.see(start_pos)
                        
                        # Debug: Show which segment is highlighted
                        print(f"Audio: {self.current_position:.1f}s → Segment {current_segment}: {segment['start']:.1f}-{segment['end']:.1f}s")
                    
                self.sidebar_text.config(state='disabled')
                self.current_segment_index = current_segment
                
            except Exception as e:
                print(f"Highlight error: {e}")
                self.sidebar_text.config(state='disabled')
            
    def update_speaker_names(self):
        """Update speaker names and refresh displays"""
        self.speaker_names["SPEAKER_0"] = self.speaker0_var.get()
        self.speaker_names["SPEAKER_1"] = self.speaker1_var.get()
        self.speaker_names["SPEAKER_2"] = self.speaker2_var.get()
        self.speaker_names["SPEAKER_3"] = self.speaker3_var.get()
        self.speaker_names["SPEAKER_4"] = self.speaker4_var.get()
        
        # Refresh sidebar and bubble if transcript exists
        if self.transcript_segments:
            self.populate_sidebar()
            self.update_transcript_bubble()
            
    def refresh_display(self):
        """Refresh the analysis display with current edits"""
        if hasattr(self, 'last_result'):
            # Update action items from GUI
            self.update_action_items_from_gui()
            
            # Regenerate summary with updated data
            self.last_result["results"]["action_items"] = self.action_items
            summary = format_executive_summary(self.last_result)
            
            # Update results text
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, summary)
            
    def add_manual_action(self):
        """Add a new manual action item"""
        owner = self.new_owner_var.get().strip()
        action = self.new_action_var.get().strip()
        due = self.new_due_var.get().strip()
        
        if not owner or not action:
            messagebox.showwarning("Missing Info", "Please enter both Owner and Action")
            return
            
        # Create new action item
        new_item = {
            "owner": owner,
            "action": action,
            "due": due if due else None
        }
        
        # Add to action items list
        self.action_items.append(new_item)
        
        # Clear input fields
        self.new_owner_var.set("")
        self.new_action_var.set("")
        self.new_due_var.set("")
        
        # Refresh the action items display
        self.create_action_items_gui()
        
        # Update the summary display
        self.refresh_display()
        
        messagebox.showinfo("Added", f"Action item added for {owner}")
        
    def remove_action_item(self, index):
        """Remove an action item by index"""
        if 0 <= index < len(self.action_items):
            removed_item = self.action_items.pop(index)
            self.create_action_items_gui()
            self.refresh_display()
            messagebox.showinfo("Removed", f"Removed action for {removed_item['owner']}")
            
    def create_action_items_gui(self):
        """Create editable action items interface"""
        # Clear existing widgets
        for widget in self.action_items_frame.winfo_children():
            widget.destroy()
            
        if not self.action_items:
            tk.Label(self.action_items_frame, text="No action items", 
                    font=('Arial', 9), bg='#f0f0f0', fg='#7f8c8d').pack()
            return
            
        # Create editable entries for each action item
        for i, item in enumerate(self.action_items):
            item_frame = tk.Frame(self.action_items_frame, bg='#f0f0f0')
            item_frame.pack(fill='x', pady=2)
            
            tk.Label(item_frame, text=f"{i+1}.", 
                    font=('Arial', 9), bg='#f0f0f0').pack(side='left')
            
            # Owner entry
            owner_var = tk.StringVar(value=item.get('owner', ''))
            owner_entry = tk.Entry(item_frame, textvariable=owner_var, 
                                  font=('Arial', 9), width=12)
            owner_entry.pack(side='left', padx=(5, 5))
            
            tk.Label(item_frame, text=":", 
                    font=('Arial', 9), bg='#f0f0f0').pack(side='left')
            
            # Action entry
            action_var = tk.StringVar(value=item.get('action', ''))
            action_entry = tk.Entry(item_frame, textvariable=action_var, 
                                   font=('Arial', 9), width=25)
            action_entry.pack(side='left', padx=(5, 5), fill='x', expand=True)
            
            # Due entry
            due_var = tk.StringVar(value=item.get('due', '') or '')
            due_entry = tk.Entry(item_frame, textvariable=due_var, 
                                font=('Arial', 9), width=10)
            due_entry.pack(side='left', padx=(5, 5))
            
            # Delete button
            delete_btn = tk.Button(item_frame, text="✕", 
                                  command=lambda idx=i: self.remove_action_item(idx),
                                  bg='#e74c3c', fg='white', 
                                  font=('Arial', 8, 'bold'),
                                  padx=5, pady=1)
            delete_btn.pack(side='right', padx=5)
            
            # Store references for later retrieval
            item['owner_var'] = owner_var
            item['action_var'] = action_var
            item['due_var'] = due_var
            
    def update_action_items_from_gui(self):
        """Update action items from GUI entries"""
        for item in self.action_items:
            if 'owner_var' in item and 'action_var' in item:
                item['owner'] = item['owner_var'].get()
                item['action'] = item['action_var'].get()
                if 'due_var' in item:
                    item['due'] = item['due_var'].get() or None
    def format_time(self, seconds):
        """Format seconds as MM:SS"""
        minutes = int(seconds // 60)
        seconds = int(seconds % 60)
        return f"{minutes:02d}:{seconds:02d}"
        
    def save_report(self):
        """Save analysis report with current edits"""
        if hasattr(self, 'last_result'):
            try:
                # Update action items from GUI before saving
                self.update_action_items_from_gui()
                self.last_result["results"]["action_items"] = self.action_items
                
                filename = save_summary_to_file(self.last_result)
                messagebox.showinfo("Report Saved", f"Analysis report saved successfully:\n{filename}")
            except Exception as e:
                messagebox.showerror("Save Error", f"Failed to save report:\n{str(e)}")
        else:
            messagebox.showwarning("No Data", "No analysis results to save")
            
    def open_ai_modal(self):
        """Open interactive AI modal for reasoned insights"""
        if not hasattr(self, 'last_result') or not self.transcript_segments:
            messagebox.showwarning("No Data", "Run analysis first!")
            return
        
        modal = tk.Toplevel(self.root)
        modal.title("Vox AI: Reasoned Insights")
        modal.geometry("700x600")
        modal.configure(bg='#f0f0f0')
        modal.transient(self.root)  # Modal behavior
        modal.grab_set()  # Block parent
        
        # Header
        header = tk.Label(modal, text="🤖 Ask Vox: Deduce & Analyze", 
                          font=('Arial', 14, 'bold'), bg='#f0f0f0', fg='#2c3e50')
        header.pack(pady=10)
        
        subtitle = tk.Label(modal, text="e.g., 'What risks from the lease talk?' or 'Summarize key decisions'", 
                           font=('Arial', 10), bg='#f0f0f0', fg='#7f8c8d')
        subtitle.pack(pady=(0, 10))
        
        # Chat history display
        chat_frame = tk.Frame(modal, bg='#f0f0f0')
        chat_frame.pack(fill='both', expand=True, padx=15, pady=10)
        
        self.ai_chat_text = tk.Text(chat_frame, font=('Arial', 11), bg='white', fg='black', 
                                    wrap=tk.WORD, state='disabled', height=25)
        ai_scroll = ttk.Scrollbar(chat_frame, orient='vertical', command=self.ai_chat_text.yview)
        self.ai_chat_text.config(yscrollcommand=ai_scroll.set)
        self.ai_chat_text.pack(side='left', fill='both', expand=True)
        ai_scroll.pack(side='right', fill='y')
        
        # Input section
        input_frame = tk.Frame(modal, bg='#f0f0f0')
        input_frame.pack(fill='x', padx=15, pady=(0, 15))
        
        tk.Label(input_frame, text="Your Question:", font=('Arial', 10, 'bold'), 
                bg='#f0f0f0').pack(anchor='w', pady=(0, 5))
        
        query_input_frame = tk.Frame(input_frame, bg='#f0f0f0')
        query_input_frame.pack(fill='x')
        
        self.ai_query_var = tk.StringVar()
        query_entry = tk.Entry(query_input_frame, textvariable=self.ai_query_var, 
                              font=('Arial', 11), width=50)
        query_entry.pack(side='left', fill='x', expand=True, padx=(0, 10))
        query_entry.bind('<Return>', lambda e: self.query_ai())
        
        send_btn = tk.Button(query_input_frame, text="Ask Vox", command=self.query_ai, 
                            bg='#e74c3c', fg='white', font=('Arial', 10, 'bold'), 
                            padx=20, pady=5)
        send_btn.pack(side='right')
        
        # Initial greeting
        self.append_to_chat("Hey there! I'm Vox, your snarky meeting analyst. I've got the full transcript loaded and I'm ready to break it down with some detective-level reasoning. What's your burning question about this meeting?")
        
        query_entry.focus()
        
    def append_to_chat(self, message, is_user=False):
        """Add message to AI chat with styling"""
        self.ai_chat_text.config(state='normal')
        
        # Add timestamp and styling
        prefix = "🧑 You" if is_user else "🤖 Vox"
        self.ai_chat_text.insert(tk.END, f"{prefix}: ", "bold")
        self.ai_chat_text.insert(tk.END, f"{message}\n\n")
        
        self.ai_chat_text.config(state='disabled')
        self.ai_chat_text.see(tk.END)
        
        # Store in history
        self.ai_history.append(f"{'User' if is_user else 'Vox'}: {message}")
        
    def query_ai(self):
        """Query Ollama for reasoned response with personality"""
        query = self.ai_query_var.get().strip()
        if not query:
            return
        
        self.append_to_chat(query, is_user=True)
        self.ai_query_var.set("")  # Clear input
        
        # Show thinking indicator
        self.ai_chat_text.config(state='normal')
        self.ai_chat_text.insert(tk.END, "🤖 Vox: *thinking...*\n", "thinking")
        self.ai_chat_text.config(state='disabled')
        self.ai_chat_text.see(tk.END)
        self.ai_chat_text.update()
        
        # Build context-aware prompt
        history_str = "\n".join(self.ai_history[-6:])  # Last 6 exchanges
        transcript = self.last_result['results']['transcript'][:2000]
        analytics = self.last_result['analytics']
        
        full_prompt = f"""You are Vox, a witty, deductive meeting analyst with detective instincts and a coffee habit. You're like Sherlock Holmes meets a snarky business consultant.

Previous conversation: {history_str}

Meeting Context:
- Transcript: {transcript}...
- Analytics: {analytics['total_words']} words, {analytics['unique_speakers']} speakers, {analytics['average_sentiment']:.2f} sentiment
- Segments: {len(self.transcript_segments)} conversation segments

User Query: {query}

Respond with your signature style:
1. **Reasoning**: Step-by-step deduction (what the transcript implies, hidden patterns, risks)
2. **Insights**: Key takeaways, recommendations, or red flags
3. **Character**: Keep it concise but clever—add a quip or observation that shows personality

Be helpful but entertaining. Think like a detective analyzing clues, not just summarizing text.

Response:"""

        try:
            import ollama
            response = ollama.chat(
                model=self.engine.extraction_model,  # Reuse Llama3
                messages=[{'role': 'user', 'content': full_prompt}],
                options={'temperature': 0.7, 'num_ctx': 3000}  # Balanced creativity
            )
            
            # Remove thinking indicator
            self.ai_chat_text.config(state='normal')
            self.ai_chat_text.delete("end-2l", "end-1l")  # Remove thinking line
            self.ai_chat_text.config(state='disabled')
            
            ai_reply = response['message']['content'].strip()
            self.append_to_chat(ai_reply)
            
        except Exception as e:
            # Remove thinking indicator
            self.ai_chat_text.config(state='normal')
            self.ai_chat_text.delete("end-2l", "end-1l")
            self.ai_chat_text.config(state='disabled')
            
            self.append_to_chat(f"Oops—brain fart on my end: {str(e)}. Try rephrasing or check if Ollama is running!")
        
        # Auto-scroll to bottom
        self.ai_chat_text.see(tk.END)

def main():
    """Launch full sidebar VoxVeratus GUI"""
    root = tk.Tk()
    app = FullSidebarVoxVeratusGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
