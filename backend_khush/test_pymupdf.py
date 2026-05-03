import fitz

doc = fitz.open()
page = doc.new_page()
shape = page.new_shape()
rect = fitz.Rect(100, 100, 200, 200)
shape.draw_rect(rect)
try:
    shape.finish(color=(1.0, 0, 0), width=4, fill=(1, 0.9, 0.2), fill_opacity=0.2)
    shape.commit()
    doc.save("test.pdf", garbage=4, deflate=True)
    print("Success")
except Exception as e:
    print(f"Error: {e}")
