#!/usr/bin/env python3
"""
VoxVeratus v2 - Professional GUI Interface
Enterprise Audio Analysis System
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import asyncio
import threading
import os
from pathlib import Path
import time
from voxveratus_engine_v2_enterprise import VoxVeratusEngineV2
from format_results import format_executive_summary, save_summary_to_file

class VoxVeratusGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("VoxVeratus v2 - Enterprise Audio Analysis")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f0f0')
        
        # Initialize engine
        self.engine = None
        self.processing = False
        
        self.setup_ui()
        
    def setup_ui(self):
        """Create the professional GUI interface"""
        
        # Header
        header_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        header_frame.pack(fill='x', padx=0, pady=0)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(header_frame, text="VoxVeratus v2", 
                              font=('Arial', 24, 'bold'), 
                              fg='white', bg='#2c3e50')
        title_label.pack(side='left', padx=20, pady=20)
        
        subtitle_label = tk.Label(header_frame, text="Enterprise Audio Analysis System", 
                                 font=('Arial', 12), 
                                 fg='#ecf0f1', bg='#2c3e50')
        subtitle_label.pack(side='left', padx=(0, 20), pady=(35, 20))
        
        # Main content area
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill='both', expand=True, padx=20, pady=20)
        
        # File selection section
        file_frame = tk.LabelFrame(main_frame, text="Audio File Selection", 
                                  font=('Arial', 12, 'bold'), 
                                  bg='#f0f0f0', padx=10, pady=10)
        file_frame.pack(fill='x', pady=(0, 20))
        
        self.file_path_var = tk.StringVar()
        file_entry = tk.Entry(file_frame, textvariable=self.file_path_var, 
                             font=('Arial', 10), width=60)
        file_entry.pack(side='left', padx=(0, 10), pady=5)
        
        browse_btn = tk.Button(file_frame, text="Browse Audio File", 
                              command=self.browse_file,
                              bg='#3498db', fg='white', 
                              font=('Arial', 10, 'bold'),
                              padx=20, pady=5)
        browse_btn.pack(side='left', pady=5)
        
        # Process button
        self.process_btn = tk.Button(main_frame, text="Analyze Audio", 
                                    command=self.start_analysis,
                                    bg='#27ae60', fg='white', 
                                    font=('Arial', 14, 'bold'),
                                    padx=40, pady=10)
        self.process_btn.pack(pady=20)
        
        # Progress section
        progress_frame = tk.LabelFrame(main_frame, text="Analysis Progress", 
                                      font=('Arial', 12, 'bold'), 
                                      bg='#f0f0f0', padx=10, pady=10)
        progress_frame.pack(fill='x', pady=(0, 20))
        
        self.progress_var = tk.StringVar(value="Ready to analyze audio file")
        progress_label = tk.Label(progress_frame, textvariable=self.progress_var, 
                                 font=('Arial', 10), bg='#f0f0f0')
        progress_label.pack(pady=5)
        
        self.progress_bar = ttk.Progressbar(progress_frame, mode='indeterminate')
        self.progress_bar.pack(fill='x', pady=5)
        
        # Results section
        results_frame = tk.LabelFrame(main_frame, text="Analysis Results", 
                                     font=('Arial', 12, 'bold'), 
                                     bg='#f0f0f0', padx=10, pady=10)
        results_frame.pack(fill='both', expand=True)
        
        self.results_text = scrolledtext.ScrolledText(results_frame, 
                                                     font=('Consolas', 10),
                                                     bg='white', fg='black',
                                                     wrap=tk.WORD)
        self.results_text.pack(fill='both', expand=True, pady=5)
        
        # Buttons frame
        buttons_frame = tk.Frame(results_frame, bg='#f0f0f0')
        buttons_frame.pack(fill='x', pady=(10, 0))
        
        save_btn = tk.Button(buttons_frame, text="Save Report", 
                            command=self.save_report,
                            bg='#f39c12', fg='white', 
                            font=('Arial', 10, 'bold'),
                            padx=20, pady=5)
        save_btn.pack(side='left', padx=(0, 10))
        
        clear_btn = tk.Button(buttons_frame, text="Clear Results", 
                             command=self.clear_results,
                             bg='#e74c3c', fg='white', 
                             font=('Arial', 10, 'bold'),
                             padx=20, pady=5)
        clear_btn.pack(side='left')
        
        # Status bar
        self.status_var = tk.StringVar(value="VoxVeratus v2 Ready")
        status_bar = tk.Label(self.root, textvariable=self.status_var, 
                             relief=tk.SUNKEN, anchor='w',
                             bg='#ecf0f1', font=('Arial', 9))
        status_bar.pack(side='bottom', fill='x')
        
    def browse_file(self):
        """Open file dialog to select audio file"""
        file_types = [
            ('Audio Files', '*.wav *.mp3 *.m4a *.flac *.ogg'),
            ('WAV Files', '*.wav'),
            ('MP3 Files', '*.mp3'),
            ('All Files', '*.*')
        ]
        
        filename = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=file_types
        )
        
        if filename:
            self.file_path_var.set(filename)
            self.status_var.set(f"Selected: {Path(filename).name}")
            
    def start_analysis(self):
        """Start audio analysis in background thread"""
        if not self.file_path_var.get():
            messagebox.showerror("Error", "Please select an audio file first")
            return
            
        if not Path(self.file_path_var.get()).exists():
            messagebox.showerror("Error", "Selected file does not exist")
            return
            
        if self.processing:
            messagebox.showwarning("Warning", "Analysis already in progress")
            return
            
        # Start analysis in background thread
        self.processing = True
        self.process_btn.config(state='disabled', text="Processing...")
        self.progress_bar.start(10)
        self.clear_results()
        
        thread = threading.Thread(target=self.run_analysis)
        thread.daemon = True
        thread.start()
        
    def run_analysis(self):
        """Run analysis in background thread"""
        try:
            # Initialize engine if needed
            if not self.engine:
                self.update_progress("Initializing VoxVeratus engine...")
                self.engine = VoxVeratusEngineV2()
                
            self.update_progress("Processing audio file...")
            
            # Run analysis
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            result = loop.run_until_complete(self.engine.analyze(self.file_path_var.get()))
            loop.close()
            
            # Update UI with results
            self.root.after(0, self.display_results, result)
            
        except Exception as e:
            self.root.after(0, self.display_error, str(e))
            
    def update_progress(self, message):
        """Update progress message"""
        self.root.after(0, lambda: self.progress_var.set(message))
        
    def display_results(self, result):
        """Display analysis results in GUI"""
        self.processing = False
        self.process_btn.config(state='normal', text="Analyze Audio")
        self.progress_bar.stop()
        
        if result["status"] == "success":
            # Format and display results
            summary = format_executive_summary(result)
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, summary)
            
            # Update status
            processing_time = result['processing_time']
            self.progress_var.set(f"Analysis complete in {processing_time:.1f} seconds")
            self.status_var.set(f"Success - {processing_time:.1f}s processing time")
            
            # Store result for saving
            self.last_result = result
            
        else:
            self.display_error(result.get('message', 'Unknown error'))
            
    def display_error(self, error_message):
        """Display error message"""
        self.processing = False
        self.process_btn.config(state='normal', text="Analyze Audio")
        self.progress_bar.stop()
        
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, f"ERROR: {error_message}")
        
        self.progress_var.set("Analysis failed")
        self.status_var.set("Error occurred during analysis")
        
        messagebox.showerror("Analysis Error", f"Analysis failed:\n{error_message}")
        
    def save_report(self):
        """Save analysis report to file"""
        if not hasattr(self, 'last_result'):
            messagebox.showwarning("Warning", "No results to save")
            return
            
        try:
            filename = save_summary_to_file(self.last_result)
            messagebox.showinfo("Success", f"Report saved to: {filename}")
            self.status_var.set(f"Report saved: {filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save report:\n{str(e)}")
            
    def clear_results(self):
        """Clear results display"""
        self.results_text.delete(1.0, tk.END)
        self.progress_var.set("Ready to analyze audio file")

def main():
    """Launch VoxVeratus GUI"""
    root = tk.Tk()
    app = VoxVeratusGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
