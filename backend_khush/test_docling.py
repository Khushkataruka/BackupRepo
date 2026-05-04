from docling.document_converter import DocumentConverter
import sys

def main():
    try:
        converter = DocumentConverter()
        print("Initialization success.")
        # Create a tiny pdf with fitz
        import fitz
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Hello world on page 1!")
        page = doc.new_page()
        page.insert_text((50, 50), "Hello world on page 2!")
        doc.save("tiny.pdf")
        
        result = converter.convert("tiny.pdf")
        doc_obj = result.document
        
        print("Exported Markdown:")
        print(doc_obj.export_to_markdown())
        
        print("\nTexts:")
        for item, level in doc_obj.iterate_items():
            try:
                prov = item.prov[0] if hasattr(item, "prov") and item.prov else None
                page_no = prov.page_no if prov else -1
                print(f"Item page: {page_no}, text: {item.text}")
            except Exception as e:
                pass
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
