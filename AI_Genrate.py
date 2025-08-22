import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageEnhance
import cv2
import numpy as np

# --- Core Application Class ---
class ImageEditorApp:
    def __init__(self, root):
        """Sets up the main window, UI elements, history, and zoom/pan support."""
        self.root = root
        self.root.title("Simple Image Editor")
        self.root.geometry("1440x900")  # Larger default size
        self.root.configure(bg="#2E2E2E")

        # --- Class Variables ---
        self.original_image = None  # PIL image (may be RGB or RGBA)
        self.processed_image = None  # PIL image after edits
        self.cv_image = None  # OpenCV image; preserves channels (BGR or BGRA)

        # History (Undo/Redo)
        self.undo_stack = []  # list[PIL.Image]
        self.redo_stack = []  # list[PIL.Image]
        self.history_limit = 30

        # Zoom/Pan
        self.zoom = 1.0
        self.fit_zoom = None
        self.user_set_zoom = False
        self.offset_x = 0
        self.offset_y = 0
        self.dragging = False
        self.last_drag_x = 0
        self.last_drag_y = 0
        self.tk_image = None  # keep reference for canvas image
        self.canvas_image_id = None
        self.ctrl_down = False

        # --- UI LAYOUT SETUP ---
        self.control_frame = tk.Frame(root, width=280, bg="#3C3C3C")
        self.control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        self.control_frame.pack_propagate(False)

        self.image_frame = tk.Frame(root, bg="#1E1E1E", padx=0, pady=0)
        self.image_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Canvas for image (no scrollbars); we handle pan via mouse drag
        self.canvas = tk.Canvas(self.image_frame, bg="#1E1E1E", highlightthickness=0, cursor="arrow")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Bindings for zoom, pan, resize
        self.canvas.bind("<MouseWheel>", self.on_mouse_wheel_zoom)  # Windows wheel
        # Block Ctrl+MouseWheel explicitly to avoid zoom when Ctrl is held
        self.canvas.bind("<Control-MouseWheel>", self._block)
        self.root.bind("<Control-MouseWheel>", self._block)
        self.canvas.bind("<Button-1>", self.on_drag_start)
        self.canvas.bind("<B1-Motion>", self.on_drag_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_drag_end)

        # Keyboard zoom (+, -, numpad)
        for seq in ("<KeyPress-+>", "<KeyPress-plus>", "<KeyPress-=>", "<KP_Add>"):
            self.root.bind(seq, self.on_key_zoom_in)
        for seq in ("<KeyPress-->", "<KeyPress-underscore>", "<KP_Subtract>"):
            self.root.bind(seq, self.on_key_zoom_out)
        # Explicitly block Ctrl-modified +/- and numpad variants from triggering zoom
        for seq in ("<Control-KeyPress-+>", "<Control-KeyPress-plus>", "<Control-KeyPress-=>", "<Control-KP_Add>",
                    "<Control-KeyPress-->", "<Control-KeyPress-underscore>", "<Control-KP_Subtract>"):
            self.root.bind(seq, self._block)

        # Undo/Redo shortcuts
        for seq in ("<Control-z>", "<Control-Z>"):
            self.root.bind(seq, self.on_kb_undo)
        for seq in ("<Control-Shift-z>", "<Control-Shift-Z>"):
            self.root.bind(seq, self.on_kb_redo)
        # Track Ctrl press/release explicitly
        self.root.bind("<KeyPress-Control_L>", self._on_ctrl_down)
        self.root.bind("<KeyRelease-Control_L>", self._on_ctrl_up)
        self.root.bind("<KeyPress-Control_R>", self._on_ctrl_down)
        self.root.bind("<KeyRelease-Control_R>", self._on_ctrl_up)

        # Window/frame resize
        self.image_frame.bind("<Configure>", self.on_frame_resize)

        # --- Control Buttons ---
        self.btn_open = tk.Button(self.control_frame, text="Open Image", command=self.open_image, **self.button_style())
        self.btn_open.pack(pady=(10, 5))

        self.btn_save = tk.Button(self.control_frame, text="Save Image", command=self.save_image, **self.button_style())
        self.btn_save.pack(pady=5)

        self.btn_revert = tk.Button(self.control_frame, text="Revert Changes", command=self.revert_changes, **self.button_style())
        self.btn_revert.pack(pady=(5, 12))

        # Undo/Redo
        self.btn_undo = tk.Button(self.control_frame, text="Undo (Ctrl+Z)", command=self.undo, **self.button_style())
        self.btn_undo.pack(pady=5)
        self.btn_redo = tk.Button(self.control_frame, text="Redo (Ctrl+Shift+Z)", command=self.redo, **self.button_style())
        self.btn_redo.pack(pady=(5, 15))

        # Compare (Original vs Edited)
        self.btn_compare = tk.Button(self.control_frame, text="Compare (Original vs Edited)", command=self.open_compare_window, **self.button_style())
        self.btn_compare.pack(pady=(5, 20))

        # Basic Operations
        self.btn_sharpen = tk.Button(self.control_frame, text="Sharpen", command=self.sharpen_image, **self.button_style())
        self.btn_sharpen.pack(pady=5)

        self.btn_denoise = tk.Button(self.control_frame, text="Reduce Noise", command=self.denoise_image, **self.button_style())
        self.btn_denoise.pack(pady=5)

        self.btn_contrast = tk.Button(self.control_frame, text="Increase Contrast", command=self.increase_contrast, **self.button_style())
        self.btn_contrast.pack(pady=5)

        
        # Advanced enhancement
        self._spacer(self.control_frame)

        self.btn_classic = tk.Button(self.control_frame, text="Classic Enhance (No AI)", command=self.classic_enhance, **self.button_style())
        self.btn_classic.pack(pady=5)

        self.btn_epsmooth = tk.Button(self.control_frame, text="Edge-Preserving Smooth", command=self.edge_preserving_smooth, **self.button_style())
        self.btn_epsmooth.pack(pady=5)

        self.btn_detail = tk.Button(self.control_frame, text="Detail Enhance", command=self.detail_enhance_image, **self.button_style())
        self.btn_detail.pack(pady=5)

        
        
        self.btn_cartoon = tk.Button(self.control_frame, text="Clean/Cartoonize", command=self.cartoonize, **self.button_style())
        self.btn_cartoon.pack(pady=5)

        self.btn_3d = tk.Button(self.control_frame, text="3D Light Effect", command=self.three_d_light_effect, **self.button_style())
        self.btn_3d.pack(pady=5)

        # Initially disable all editing buttons
        self.update_button_states()

    def _spacer(self, parent):
        tk.Label(parent, text="", bg=parent["bg"]).pack(pady=8)

    def button_style(self):
        return {
            "bg": "#555555",
            "fg": "white",
            "font": ("Arial", 10, "bold"),
            "relief": tk.RAISED,
            "borderwidth": 2,
            "width": 28,
            "pady": 5,
        }

    # --- FILE HANDLING METHODS ---
    def open_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not file_path:
            return
        self.original_image = Image.open(file_path)
        self.processed_image = self.original_image.copy()
        self.cv_image = self.pil_to_cv(self.processed_image)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.user_set_zoom = False
        self.fit_zoom = None
        self.offset_x, self.offset_y = 0, 0
        self.display_image(self.processed_image)
        self.update_button_states()

    def save_image(self):
        if self.processed_image is None:
            messagebox.showerror("Error", "No image to save.")
            return
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG file", "*.png"), ("JPEG file", "*.jpg"), ("WEBP file", "*.webp")],
        )
        if not file_path:
            return
        try:
            if file_path.lower().endswith((".jpg", ".jpeg")):
                self.processed_image.convert("RGB").save(file_path, quality=95)
            else:
                self.processed_image.save(file_path)
            messagebox.showinfo("Success", f"Image saved successfully to:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Save Error", f"Could not save the image.\nError: {e}")

    def revert_changes(self):
        if self.original_image is None:
            return
        self.processed_image = self.original_image.copy()
        self.cv_image = self.pil_to_cv(self.processed_image)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.user_set_zoom = False
        self.fit_zoom = None
        self.offset_x, self.offset_y = 0, 0
        self.display_image(self.processed_image)
        self.update_button_states()

    # --- HISTORY ---
    def _push_undo(self):
        if self.processed_image is None:
            return
        self.undo_stack.append(self.processed_image.copy())
        if len(self.undo_stack) > self.history_limit:
            self.undo_stack.pop(0)

    def undo(self):
        if not self.undo_stack:
            return
        self.redo_stack.append(self.processed_image.copy())
        prev = self.undo_stack.pop()
        self.processed_image = prev
        self.cv_image = self.pil_to_cv(prev)
        self.display_image(self.processed_image)
        self.update_button_states()

    def redo(self):
        if not self.redo_stack:
            return
        self.undo_stack.append(self.processed_image.copy())
        nxt = self.redo_stack.pop()
        self.processed_image = nxt
        self.cv_image = self.pil_to_cv(nxt)
        self.display_image(self.processed_image)
        self.update_button_states()

    # Keyboard wrappers for undo/redo
    def on_kb_undo(self, event=None):
        self.undo()

    def on_kb_redo(self, event=None):
        self.redo()

    def apply_result(self, new_cv_or_pil_image):
        """Push current state to undo, clear redo, then update image."""
        self._push_undo()
        self.redo_stack.clear()
        self.update_processed_image(new_cv_or_pil_image)
        self.update_button_states()

    # --- IMAGE PROCESSING METHODS ---
    def sharpen_image(self):
        if self.cv_image is None:
            return
        color, alpha = self._split_color_alpha(self.cv_image)
        blur = cv2.GaussianBlur(color, (0, 0), sigmaX=1.0)
        sharpened = cv2.addWeighted(color, 1.5, blur, -0.5, 0)
        out = self._merge_color_alpha(sharpened, alpha)
        self.apply_result(out)

    def denoise_image(self):
        if self.cv_image is None:
            return
        color, alpha = self._split_color_alpha(self.cv_image)
        denoised = cv2.bilateralFilter(color, d=9, sigmaColor=75, sigmaSpace=75)
        out = self._merge_color_alpha(denoised, alpha)
        self.apply_result(out)

    def increase_contrast(self):
        if self.processed_image is None:
            return
        pil_img = self.processed_image
        if pil_img.mode == "RGBA":
            rgb, a = pil_img.convert("RGB"), pil_img.split()[3]
            contrasted = ImageEnhance.Contrast(rgb).enhance(1.5)
            pil_out = Image.merge("RGBA", (*contrasted.split(), a))
        else:
            pil_out = ImageEnhance.Contrast(pil_img).enhance(1.5)
        self.apply_result(pil_out)

    
    def edge_preserving_smooth(self):
        if self.cv_image is None:
            return
        color, alpha = self._split_color_alpha(self.cv_image)
        if hasattr(cv2, 'edgePreservingFilter'):
            try:
                smooth = cv2.edgePreservingFilter(color, flags=1, sigma_s=60, sigma_r=0.35)
            except Exception:
                smooth = self._iterative_bilateral(color, iters=2, d=9, sc=60, ss=60)
        else:
            smooth = self._iterative_bilateral(color, iters=2, d=9, sc=60, ss=60)
        out = self._merge_color_alpha(smooth, alpha)
        self.apply_result(out)

    def detail_enhance_image(self):
        if self.cv_image is None:
            return
        color, alpha = self._split_color_alpha(self.cv_image)
        enhanced = None
        if hasattr(cv2, 'detailEnhance'):
            try:
                enhanced = cv2.detailEnhance(color, sigma_s=10, sigma_r=0.15)
            except Exception:
                enhanced = None
        if enhanced is None:
            lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l2 = clahe.apply(l)
            tmp = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
            blur = cv2.GaussianBlur(tmp, (0, 0), sigmaX=0.8)
            enhanced = cv2.addWeighted(tmp, 1.4, blur, -0.4, 0)
        out = self._merge_color_alpha(enhanced, alpha)
        self.apply_result(out)

    
    def classic_enhance(self):
        if self.cv_image is None:
            return
        color, alpha = self._split_color_alpha(self.cv_image)
        # CLAHE on luminance
        lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l2 = clahe.apply(l)
        enh = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
        # Guided filter edge-preserving refinement
        gray = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        enh_f = enh.astype(np.float32) / 255.0
        guided = np.clip(self._guided_filter(gray, enh_f, radius=3, eps=1e-3) * 255.0, 0, 255).astype(np.uint8)
        # Mild unsharp mask
        blur = cv2.GaussianBlur(guided, (0, 0), 0.8)
        sharp = cv2.addWeighted(guided, 1.25, blur, -0.25, 0)
        out = self._merge_color_alpha(sharp, alpha)
        self.apply_result(out)

    
    def cartoonize(self):
        if self.cv_image is None:
            return
        color, alpha = self._split_color_alpha(self.cv_image)
        smooth = self._iterative_bilateral(color, iters=2, d=9, sc=60, ss=60)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        toon = cv2.bitwise_and(smooth, edges)
        out = self._merge_color_alpha(toon, alpha)
        self.apply_result(out)

    def three_d_light_effect(self):
        if self.cv_image is None:
            return
        color, alpha = self._split_color_alpha(self.cv_image)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        gray = gray.astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        nx, ny, nz = -gx, -gy, np.ones_like(gray)
        norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
        nx /= norm
        ny /= norm
        nz /= norm
        L = np.array([0.5, -0.5, 1.0], dtype=np.float32)
        L = L / np.linalg.norm(L)
        intensity = nx * L[0] + ny * L[1] + nz * L[2]
        intensity = np.clip(intensity, 0.0, 1.0)
        col = color.astype(np.float32) / 255.0
        shaded = col * (0.6 + 0.6 * intensity[..., None])
        shaded = np.clip(shaded * 255.0, 0, 255).astype(np.uint8)
        out = self._merge_color_alpha(shaded, alpha)
        self.apply_result(out)

    # --- COMPARE WINDOW ---
    def open_compare_window(self):
        if self.original_image is None or self.processed_image is None:
            return
        win = tk.Toplevel(self.root)
        win.title("Compare: Original vs Edited")
        win.geometry("1200x700")
        win.configure(bg="#2E2E2E")

        container = tk.Frame(win, bg="#2E2E2E")
        container.pack(fill=tk.BOTH, expand=True)
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)
        container.grid_columnconfigure(1, weight=1)

        canvas_l = tk.Canvas(container, bg="#1E1E1E", highlightthickness=0)
        canvas_r = tk.Canvas(container, bg="#1E1E1E", highlightthickness=0)
        canvas_l.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        canvas_r.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)

        def render_to_canvas(canvas, pil_img):
            cw = canvas.winfo_width() or 580
            ch = canvas.winfo_height() or 640
            w, h = pil_img.size
            scale = min(cw / max(1, w), ch / max(1, h))
            disp = pil_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
            tk_img = ImageTk.PhotoImage(disp)
            canvas.delete("all")
            canvas.create_image((cw - disp.width) // 2, (ch - disp.height) // 2, image=tk_img, anchor="nw")
            canvas.image_ref = tk_img

        def on_resize(_):
            render_to_canvas(canvas_l, self.original_image)
            render_to_canvas(canvas_r, self.processed_image)

        container.bind("<Configure>", on_resize)
        canvas_l.bind("<Configure>", on_resize)
        canvas_r.bind("<Configure>", on_resize)

        btn_frame = tk.Frame(win, bg="#2E2E2E")
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM)
        back_btn = tk.Button(btn_frame, text="Back to Editor", command=win.destroy, **self.button_style())
        back_btn.pack(pady=8)

        win.after(50, on_resize)

    # --- ZOOM/PAN/RENDER HELPERS ---
    def on_frame_resize(self, event):
        if self.processed_image is None:
            return
        if not self.user_set_zoom or self.fit_zoom is None:
            self.fit_zoom = self._compute_fit_zoom()
            self.zoom = self.fit_zoom
            # Center image in the canvas
            cw = max(1, self.canvas.winfo_width())
            ch = max(1, self.canvas.winfo_height())
            disp_w = int(self.processed_image.size[0] * self.zoom)
            disp_h = int(self.processed_image.size[1] * self.zoom)
            self.offset_x = (cw - disp_w) // 2
            self.offset_y = (ch - disp_h) // 2
        self._render_to_canvas()

    def _block(self, event):
        return "break"

    def _on_ctrl_down(self, event=None):
        self.ctrl_down = True

    def _on_ctrl_up(self, event=None):
        self.ctrl_down = False

    def on_mouse_wheel_zoom(self, event):
        if self.processed_image is None:
            return
        # Ignore mouse-wheel zoom when Ctrl is pressed to prevent accidental zooming
        try:
            if (event.state & 0x0004) or self.ctrl_down:
                return
        except Exception:
            pass
        delta = event.delta
        if delta == 0:
            return
        factor = 1.1 if delta > 0 else 1 / 1.1
        # Zoom anchored at cursor position
        self._apply_zoom(factor, anchor_x=event.x, anchor_y=event.y)

    def on_key_zoom_in(self, event):
        if self.processed_image is None:
            return
        # Ignore if Ctrl is held
        try:
            if (event.state & 0x0004) or self.ctrl_down:
                return
        except Exception:
            pass
        self._apply_zoom(1.1)

    def on_key_zoom_out(self, event):
        if self.processed_image is None:
            return
        # Ignore if Ctrl is held
        try:
            if (event.state & 0x0004) or self.ctrl_down:
                return
        except Exception:
            pass
        self._apply_zoom(1 / 1.1)

    def on_drag_start(self, event):
        self.dragging = True
        self.last_drag_x = event.x
        self.last_drag_y = event.y
        self.canvas.configure(cursor="fleur")

    def on_drag_move(self, event):
        if not self.dragging:
            return
        dx = event.x - self.last_drag_x
        dy = event.y - self.last_drag_y
        self.offset_x += dx
        self.offset_y += dy
        self.last_drag_x = event.x
        self.last_drag_y = event.y
        self._render_to_canvas()

    def on_drag_end(self, event):
        self.dragging = False
        self.canvas.configure(cursor="arrow")

    def _apply_zoom(self, factor, anchor_x=None, anchor_y=None):
        self.user_set_zoom = True
        if anchor_x is None or anchor_y is None:
            # default anchor: canvas center
            anchor_x = self.canvas.winfo_width() / 2
            anchor_y = self.canvas.winfo_height() / 2
        # Image coords under cursor before zoom
        if self.processed_image is None:
            return
        img_x = (anchor_x - self.offset_x) / self.zoom
        img_y = (anchor_y - self.offset_y) / self.zoom
        # Apply zoom limits
        new_zoom = self.zoom * factor
        new_zoom = max(0.05, min(16.0, new_zoom))
        # Update offsets so the same image point stays under the cursor
        self.offset_x = anchor_x - img_x * new_zoom
        self.offset_y = anchor_y - img_y * new_zoom
        self.zoom = new_zoom
        self._render_to_canvas()

    def update_processed_image(self, new_cv_or_pil_image):
        if isinstance(new_cv_or_pil_image, np.ndarray):
            self.cv_image = new_cv_or_pil_image
            self.processed_image = self.cv_to_pil(new_cv_or_pil_image)
        else:
            self.processed_image = new_cv_or_pil_image
            self.cv_image = self.pil_to_cv(new_cv_or_pil_image)
        # Reset fit zoom for new image unless user has set a zoom explicitly
        if not self.user_set_zoom:
            self.fit_zoom = None
            self.offset_x, self.offset_y = 0, 0
        self.display_image(self.processed_image)

    def display_image(self, pil_image):
        if pil_image is None:
            return
        if self.fit_zoom is None:
            self.fit_zoom = self._compute_fit_zoom()
            self.zoom = self.fit_zoom
            # Center image
            cw = max(1, self.canvas.winfo_width())
            ch = max(1, self.canvas.winfo_height())
            disp_w = int(self.processed_image.size[0] * self.zoom)
            disp_h = int(self.processed_image.size[1] * self.zoom)
            self.offset_x = (cw - disp_w) // 2
            self.offset_y = (ch - disp_h) // 2
        self._render_to_canvas()

    def _compute_fit_zoom(self):
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        w, h = self.processed_image.size
        return min(cw / max(1, w), ch / max(1, h))

    def _render_to_canvas(self):
        if self.processed_image is None:
            return
        w, h = self.processed_image.size
        disp_w = max(1, int(w * self.zoom))
        disp_h = max(1, int(h * self.zoom))
        img_copy = self.processed_image.resize((disp_w, disp_h), Image.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(img_copy)
        self.canvas.delete("all")
        self.canvas_image_id = self.canvas.create_image(self.offset_x, self.offset_y, image=self.tk_image, anchor="nw")

    def update_button_states(self):
        has_img = self.original_image is not None
        state = tk.NORMAL if has_img else tk.DISABLED
        self.btn_save.config(state=state)
        self.btn_revert.config(state=state)
        self.btn_sharpen.config(state=state)
        self.btn_denoise.config(state=state)
        self.btn_contrast.config(state=state)
        self.btn_classic.config(state=state)
        self.btn_epsmooth.config(state=state)
        self.btn_detail.config(state=state)
        self.btn_cartoon.config(state=state)
        self.btn_3d.config(state=state)
        self.btn_compare.config(state=state)
        self.btn_undo.config(state=(tk.NORMAL if self.undo_stack else tk.DISABLED))
        self.btn_redo.config(state=(tk.NORMAL if self.redo_stack else tk.DISABLED))

    def _iterative_bilateral(self, img, iters=2, d=9, sc=60, ss=60):
        out = img.copy()
        for _ in range(max(1, iters)):
            out = cv2.bilateralFilter(out, d=d, sigmaColor=sc, sigmaSpace=ss)
        return out

    def _guided_filter(self, I_gray, p_color, radius=4, eps=1e-3):
        """Guided filter for color input p with gray guidance I (both float32 in [0,1])."""
        if p_color.ndim == 2:
            p_color = p_color[..., None]
        h, w = I_gray.shape
        k = (2 * radius + 1, 2 * radius + 1)
        mean_I = cv2.boxFilter(I_gray, ddepth=-1, ksize=k)
        mean_II = cv2.boxFilter(I_gray * I_gray, ddepth=-1, ksize=k)
        var_I = mean_II - mean_I * mean_I
        out_ch = []
        for c in range(p_color.shape[2]):
            p = p_color[:, :, c]
            mean_p = cv2.boxFilter(p, ddepth=-1, ksize=k)
            mean_Ip = cv2.boxFilter(I_gray * p, ddepth=-1, ksize=k)
            cov_Ip = mean_Ip - mean_I * mean_p
            a = cov_Ip / (var_I + eps)
            b = mean_p - a * mean_I
            mean_a = cv2.boxFilter(a, ddepth=-1, ksize=k)
            mean_b = cv2.boxFilter(b, ddepth=-1, ksize=k)
            q = mean_a * I_gray + mean_b
            out_ch.append(q)
        q_color = np.stack(out_ch, axis=2)
        return q_color

    def _split_color_alpha(self, cv_img):
        if cv_img is None:
            return None, None
        if cv_img.ndim == 2:
            color = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2BGR)
            return color, None
        if cv_img.shape[2] == 4:
            b, g, r, a = cv2.split(cv_img)
            color = cv2.merge([b, g, r])
            return color, a
        else:
            return cv_img, None

    def _merge_color_alpha(self, color_bgr, alpha):
        if alpha is None:
            return color_bgr
        b, g, r = cv2.split(color_bgr)
        return cv2.merge([b, g, r, alpha])

    def pil_to_cv(self, pil_image):
        arr = np.array(pil_image)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
        else:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def cv_to_pil(self, cv_image):
        if cv_image.ndim == 2:
            return Image.fromarray(cv_image)
        if cv_image.shape[2] == 4:
            return Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGRA2RGBA))
        else:
            return Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))


# --- Main execution block ---
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageEditorApp(root)
    root.mainloop()
