#!/usr/bin/env python3
"""
VoxVeratus v2 - GUI with Synced Audio Playback + Sidebar Scroll
Rolling transcript bubble + full transcript sidebar
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import asyncio
import threading
import os
import time
from pathlib import Path
import pygame
from voxveratus_engine_v2_enterprise import VoxVeratusEngineV2
from format_results import format_executive_summary, save_summary_to_file

class SidebarVoxVeratusGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("VoxVeratus v2 - Synced Audio Analysis with Sidebar")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        # Initialize pygame for audio
        pygame.mixer.init()
        
        # State variables
        self.engine = None
        self.processing = False
        self.audio_file = None
        self.transcript_segments = []
        self.is_playing = False
        self.current_position = 0
        self.audio_length = 0
        self.current_segment_index = -1
        
        self.setup_ui()
        self.start_position_updater()
        
    def setup_ui(self):
        """Create the GUI with sidebar"""
        
        # Header
        header_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        header_frame.pack(fill='x')
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(header_frame, text="VoxVeratus v2", 
                              font=('Arial', 24, 'bold'), 
                              fg='white', bg='#2c3e50')
        title_label.pack(side='left', padx=20, pady=20)
        
        subtitle_label = tk.Label(header_frame, text="Synced Audio Analysis", 
                                 font=('Arial', 12), 
                                 fg='#ecf0f1', bg='#2c3e50')
        subtitle_label.pack(side='left', padx=(0, 20), pady=(35, 20))
        
        # Main container with sidebar
        main_container = tk.Frame(self.root, bg='#f0f0f0')
        main_container.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Left panel (main controls)
        left_panel = tk.Frame(main_container, bg='#f0f0f0')
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        # Right panel (sidebar)
        right_panel = tk.Frame(main_container, bg='#f0f0f0', width=400)
        right_panel.pack(side='right', fill='y', padx=(10, 0))
        right_panel.pack_propagate(False)
        
        # === LEFT PANEL CONTENT ===
        
        # File selection
        file_frame = tk.LabelFrame(left_panel, text="Audio File", 
                                  font=('Arial', 12, 'bold'), 
                                  bg='#f0f0f0', padx=10, pady=10)
        file_frame.pack(fill='x', pady=(0, 20))
        
        self.file_path_var = tk.StringVar()
        file_entry = tk.Entry(file_frame, textvariable=self.file_path_var, 
                             font=('Arial', 10), width=40)
        file_entry.pack(side='left', padx=(0, 10), pady=5)
        
        browse_btn = tk.Button(file_frame, text="Browse", 
                              command=self.browse_file,
                              bg='#3498db', fg='white', 
                              font=('Arial', 10, 'bold'),
                              padx=15, pady=5)
        browse_btn.pack(side='left', pady=5)
        
        self.analyze_btn = tk.Button(file_frame, text="Analyze", 
                                    command=self.start_analysis,
                                    bg='#27ae60', fg='white', 
                                    font=('Arial', 10, 'bold'),
                                    padx=15, pady=5)
        self.analyze_btn.pack(side='right', pady=5)
        
        # Audio player section
        player_frame = tk.LabelFrame(left_panel, text="Audio Player", 
                                    font=('Arial', 12, 'bold'), 
                                    bg='#f0f0f0', padx=10, pady=10)
        player_frame.pack(fill='x', pady=(0, 20))
        
        # Player controls
        controls_frame = tk.Frame(player_frame, bg='#f0f0f0')
        controls_frame.pack(fill='x', pady=5)
        
        self.play_btn = tk.Button(controls_frame, text="▶ Play", 
                                 command=self.toggle_playback,
                                 bg='#e74c3c', fg='white', 
                                 font=('Arial', 12, 'bold'),
                                 padx=20, pady=5, state='disabled')
        self.play_btn.pack(side='left', padx=(0, 10))
        
        self.position_var = tk.StringVar(value="00:00 / 00:00")
        position_label = tk.Label(controls_frame, textvariable=self.position_var, 
                                 font=('Arial', 10), bg='#f0f0f0')
        position_label.pack(side='left', padx=10)
        
        # Progress bar
        self.audio_progress = ttk.Scale(controls_frame, from_=0, to=100, 
                                       orient='horizontal', 
                                       command=self.seek_audio)
        self.audio_progress.pack(side='right', fill='x', expand=True, padx=10)
        
        # Rolling transcript bubble
        bubble_frame = tk.LabelFrame(left_panel, text="Live Transcript", 
                                    font=('Arial', 12, 'bold'), 
                                    bg='#f0f0f0', padx=15, pady=15)
        bubble_frame.pack(fill='x', pady=(0, 20))
        
        # Transcript bubble
        self.transcript_bubble = tk.Text(bubble_frame, height=4, 
                                        font=('Arial', 14), 
                                        bg='#ecf0f1', fg='#2c3e50',
                                        relief='flat', bd=10,
                                        wrap=tk.WORD, state='disabled')
        self.transcript_bubble.pack(fill='x', pady=10)
        
        # Speaker indicator
        self.speaker_var = tk.StringVar(value="Ready to analyze")
        speaker_label = tk.Label(bubble_frame, textvariable=self.speaker_var, 
                                font=('Arial', 10, 'bold'), 
                                bg='#f0f0f0', fg='#7f8c8d')
        speaker_label.pack()
        
        # Analysis progress
        progress_frame = tk.LabelFrame(left_panel, text="Analysis Progress", 
                                      font=('Arial', 12, 'bold'), 
                                      bg='#f0f0f0', padx=10, pady=10)
        progress_frame.pack(fill='x', pady=(0, 20))
        
        self.progress_var = tk.StringVar(value="Select audio file to begin")
        progress_label = tk.Label(progress_frame, textvariable=self.progress_var, 
                                 font=('Arial', 10), bg='#f0f0f0')
        progress_label.pack(pady=5)
        
        self.progress_bar = ttk.Progressbar(progress_frame, mode='indeterminate')
        self.progress_bar.pack(fill='x', pady=5)
        
        # Results summary
        results_frame = tk.LabelFrame(left_panel, text="Analysis Summary", 
                                     font=('Arial', 12, 'bold'), 
                                     bg='#f0f0f0', padx=10, pady=10)
        results_frame.pack(fill='both', expand=True)
        
        self.results_text = scrolledtext.ScrolledText(results_frame, 
                                                     font=('Consolas', 9),
                                                     bg='white', fg='black',
                                                     wrap=tk.WORD, height=6)
        self.results_text.pack(fill='both', expand=True, pady=5)
        
        save_btn = tk.Button(results_frame, text="Save Report", 
                            command=self.save_report,
                            bg='#f39c12', fg='white', 
                            font=('Arial', 10, 'bold'),
                            padx=20, pady=5)
        save_btn.pack(pady=(10, 0))
        
        # === RIGHT PANEL (SIDEBAR) ===
        
        sidebar_frame = tk.LabelFrame(right_panel, text="Full Transcript", 
                                     font=('Arial', 12, 'bold'), 
                                     bg='#f0f0f0', padx=10, pady=10)
        sidebar_frame.pack(fill='both', expand=True)
        
        # Transcript sidebar with timestamps
        self.sidebar_text = tk.Text(sidebar_frame, 
                                   font=('Arial', 10),
                                   bg='white', fg='black',
                                   wrap=tk.WORD, state='disabled')
        
        sidebar_scroll = ttk.Scrollbar(sidebar_frame, orient='vertical', 
                                      command=self.sidebar_text.yview)
        self.sidebar_text.configure(yscrollcommand=sidebar_scroll.set)
        
        self.sidebar_text.pack(side='left', fill='both', expand=True)
        sidebar_scroll.pack(side='right', fill='y')
        
        # Configure text tags for highlighting
        self.sidebar_text.tag_configure("current", background="#3498db", foreground="white")
        self.sidebar_text.tag_configure("speaker0", foreground="#2980b9")
        self.sidebar_text.tag_configure("speaker1", foreground="#27ae60")
        self.sidebar_text.tag_configure("timestamp", foreground="#7f8c8d", font=('Arial', 8))
        
    def browse_file(self):
        """Browse for audio file"""
        file_types = [
            ('Audio Files', '*.wav *.mp3 *.m4a *.flac'),
            ('All Files', '*.*')
        ]
        
        filename = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=file_types
        )
        
        if filename:
            self.file_path_var.set(filename)
            self.audio_file = filename
            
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
                self.update_progress("Initializing engine...")
                self.engine = VoxVeratusEngineV2()
                
            self.update_progress("Analyzing audio...")
            
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            result = loop.run_until_complete(self.engine.analyze(self.audio_file))
            loop.close()
            
            self.root.after(0, self.display_results, result)
            
        except Exception as e:
            self.root.after(0, self.display_error, str(e))
            
    def display_results(self, result):
        """Display analysis results and populate sidebar"""
        self.processing = False
        self.analyze_btn.config(state='normal', text="Analyze")
        self.progress_bar.stop()
        
        if result["status"] == "success":
            # Store transcript segments
            self.transcript_segments = result["results"]["diarized_segments"]
            
            # Display summary
            summary = format_executive_summary(result)
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, summary)
            
            # Populate sidebar with full transcript
            self.populate_sidebar()
            
            # Enable audio player
            self.load_audio()
            self.play_btn.config(state='normal')
            
            # Update status
            processing_time = result['processing_time']
            self.progress_var.set(f"Analysis complete - {processing_time:.1f}s")
            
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
            
            # Speaker and text
            speaker = segment["speaker"]
            text = segment["text"]
            
            # Insert with tags
            self.sidebar_text.insert(tk.END, f"{timestamp}\n", "timestamp")
            
            speaker_tag = "speaker0" if "0" in speaker else "speaker1"
            self.sidebar_text.insert(tk.END, f"{speaker}: ", speaker_tag)
            self.sidebar_text.insert(tk.END, f"{text}\n\n")
            
            # Store line positions for highlighting
            segment["sidebar_start"] = f"{i*4+2}.0"
            segment["sidebar_end"] = f"{i*4+3}.end"
            
        self.sidebar_text.config(state='disabled')
        
    def display_error(self, error):
        """Display error message"""
        self.processing = False
        self.analyze_btn.config(state='normal', text="Analyze")
        self.progress_bar.stop()
        self.progress_var.set("Analysis failed")
        messagebox.showerror("Error", f"Analysis failed: {error}")
        
    def update_progress(self, message):
        """Update progress message"""
        self.root.after(0, lambda: self.progress_var.set(message))
        
    def load_audio(self):
        """Load audio file for playback"""
        try:
            pygame.mixer.music.load(self.audio_file)
            self.audio_length = max(seg["end"] for seg in self.transcript_segments)
            self.update_transcript_bubble()
        except Exception as e:
            messagebox.showerror("Audio Error", f"Could not load audio: {e}")
            
    def toggle_playback(self):
        """Toggle audio playback"""
        if self.is_playing:
            pygame.mixer.music.pause()
            self.play_btn.config(text="▶ Play")
            self.is_playing = False
        else:
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.unpause()
            else:
                pygame.mixer.music.play(start=self.current_position)
            self.play_btn.config(text="⏸ Pause")
            self.is_playing = True
            
    def seek_audio(self, value):
        """Seek to position in audio"""
        if self.audio_length > 0:
            self.current_position = float(value) * self.audio_length / 100
            self.update_transcript_bubble()
            self.highlight_current_segment()
            
    def start_position_updater(self):
        """Start the position update loop"""
        self.update_position()
        
    def update_position(self):
        """Update playback position and transcript"""
        if self.is_playing and pygame.mixer.music.get_busy():
            self.current_position += 0.1
            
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
            
        elif self.is_playing and not pygame.mixer.music.get_busy():
            # Audio finished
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
            self.speaker_var.set(f"🎤 {current_speaker}")
            
    def highlight_current_segment(self):
        """Highlight current segment in sidebar"""
        if not self.transcript_segments:
            return
            
        # Find current segment
        current_segment = None
        for i, segment in enumerate(self.transcript_segments):
            if segment["start"] <= self.current_position <= segment["end"]:
                current_segment = i
                break
                
        # Update highlighting
        if current_segment is not None and current_segment != self.current_segment_index:
            self.sidebar_text.config(state='normal')
            
            # Remove previous highlighting
            self.sidebar_text.tag_remove("current", "1.0", tk.END)
            
            # Add new highlighting
            if "sidebar_start" in self.transcript_segments[current_segment]:
                start_pos = self.transcript_segments[current_segment]["sidebar_start"]
                end_pos = self.transcript_segments[current_segment]["sidebar_end"]
                self.sidebar_text.tag_add("current", start_pos, end_pos)
                
                # Auto-scroll to current segment
                self.sidebar_text.see(start_pos)
                
            self.sidebar_text.config(state='disabled')
            self.current_segment_index = current_segment
            
    def format_time(self, seconds):
        """Format seconds as MM:SS"""
        minutes = int(seconds // 60)
        seconds = int(seconds % 60)
        return f"{minutes:02d}:{seconds:02d}"
        
    def save_report(self):
        """Save analysis report"""
        if hasattr(self, 'last_result'):
            try:
                filename = save_summary_to_file(self.last_result)
                messagebox.showinfo("Success", f"Report saved: {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Save failed: {e}")
        else:
            messagebox.showwarning("Warning", "No results to save")

def main():
    """Launch sidebar VoxVeratus GUI"""
    root = tk.Tk()
    app = SidebarVoxVeratusGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
