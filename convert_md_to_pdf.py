"""
Convert Markdown files to PDF using markdown2pdf or alternative methods
"""

import os
import sys

def check_and_install_libraries():
    """Check and install required libraries for PDF conversion"""
    libraries_to_try = [
        ('markdown2pdf', 'markdown2pdf'),
        ('md2pdf', 'md2pdf'),
        ('fpdf2', 'fpdf2'),
        ('reportlab', 'reportlab'),
        ('weasyprint', 'weasyprint'),
    ]
    
    for lib_import, lib_install in libraries_to_try:
        try:
            __import__(lib_import.split('.')[0])
            return lib_import
        except ImportError:
            continue
    
    # If no libraries found, try to install markdown2pdf
    print("No PDF conversion libraries found. Attempting to install markdown2pdf...")
    try:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "markdown2pdf"])
        return 'markdown2pdf'
    except:
        print("Failed to install markdown2pdf")
        return None

def convert_with_markdown2pdf(md_file, pdf_file):
    """Convert using markdown2pdf library"""
    from markdown2pdf import convert_md_to_pdf
    
    with open(md_file, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    convert_md_to_pdf(pdf_file, md_content)
    print(f"✓ Converted: {md_file} -> {pdf_file}")

def convert_with_md2pdf(md_file, pdf_file):
    """Convert using md2pdf library"""
    from md2pdf.core import md2pdf
    
    md2pdf(pdf_file, md_file=md_file)
    print(f"✓ Converted: {md_file} -> {pdf_file}")

def convert_with_fpdf(md_file, pdf_file):
    """Convert using FPDF2 library with basic markdown parsing"""
    from fpdf import FPDF
    import re
    
    class PDF(FPDF):
        def __init__(self):
            super().__init__()
            self.set_auto_page_break(auto=True, margin=15)
            
    pdf = PDF()
    pdf.add_page()
    pdf.set_font("Arial", size=10)
    
    with open(md_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    for line in lines:
        line = line.rstrip()
        
        # Headers
        if line.startswith('# '):
            pdf.set_font("Arial", 'B', 16)
            pdf.cell(0, 10, line[2:], ln=True)
            pdf.set_font("Arial", size=10)
        elif line.startswith('## '):
            pdf.set_font("Arial", 'B', 14)
            pdf.cell(0, 8, line[3:], ln=True)
            pdf.set_font("Arial", size=10)
        elif line.startswith('### '):
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 7, line[4:], ln=True)
            pdf.set_font("Arial", size=10)
        # Bold text
        elif '**' in line:
            line = re.sub(r'\*\*(.*?)\*\*', r'\1', line)
            pdf.cell(0, 6, line, ln=True)
        # Regular lines
        elif line:
            # Remove markdown syntax
            line = re.sub(r'[`*_]', '', line)
            # Handle lines that are too long
            if len(line) > 100:
                words = line.split()
                current_line = ""
                for word in words:
                    if len(current_line + word) < 100:
                        current_line += word + " "
                    else:
                        pdf.cell(0, 6, current_line.strip(), ln=True)
                        current_line = word + " "
                if current_line:
                    pdf.cell(0, 6, current_line.strip(), ln=True)
            else:
                pdf.cell(0, 6, line, ln=True)
        else:
            pdf.ln(2)
    
    pdf.output(pdf_file)
    print(f"✓ Converted: {md_file} -> {pdf_file}")

def convert_with_html_intermediate(md_file, pdf_file):
    """Convert markdown to HTML then to PDF using built-in libraries"""
    import markdown
    
    # Read markdown file
    with open(md_file, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # Convert to HTML
    html_content = markdown.markdown(md_content, extensions=['tables', 'fenced_code'])
    
    # Add CSS styling
    html_with_style = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body {{ 
                font-family: Arial, sans-serif; 
                line-height: 1.6; 
                max-width: 900px; 
                margin: 0 auto;
                padding: 20px;
            }}
            h1 {{ color: #333; border-bottom: 2px solid #333; padding-bottom: 10px; }}
            h2 {{ color: #555; margin-top: 30px; }}
            h3 {{ color: #666; }}
            table {{ 
                border-collapse: collapse; 
                width: 100%; 
                margin: 20px 0;
            }}
            th, td {{ 
                border: 1px solid #ddd; 
                padding: 8px; 
                text-align: left;
            }}
            th {{ 
                background-color: #f2f2f2; 
                font-weight: bold;
            }}
            code {{ 
                background-color: #f4f4f4; 
                padding: 2px 4px; 
                border-radius: 3px;
            }}
            pre {{ 
                background-color: #f4f4f4; 
                padding: 10px; 
                border-radius: 5px;
                overflow-x: auto;
            }}
            strong {{ font-weight: bold; color: #333; }}
            em {{ font-style: italic; }}
            ul, ol {{ margin-left: 20px; }}
            blockquote {{ 
                border-left: 4px solid #ddd; 
                padding-left: 15px; 
                margin-left: 0;
                color: #666;
            }}
        </style>
    </head>
    <body>
        {html_content}
    </body>
    </html>
    """
    
    # Save HTML temporarily
    html_file = md_file.replace('.md', '.html')
    with open(html_file, 'w', encoding='utf-8') as f:
        f.write(html_with_style)
    
    print(f"✓ Created HTML: {html_file}")
    print(f"Note: To convert to PDF, open {html_file} in a browser and print to PDF")
    
    # Try to use weasyprint if available
    try:
        import weasyprint
        weasyprint.HTML(filename=html_file).write_pdf(pdf_file)
        print(f"✓ Converted: {md_file} -> {pdf_file}")
        os.remove(html_file)  # Clean up HTML file
    except ImportError:
        print(f"ℹ️  WeasyPrint not available. HTML file created at: {html_file}")
        print("   Open this file in a browser and use 'Print to PDF' feature")

def main():
    """Main conversion function"""
    # List of markdown files to convert
    md_files = [
        "AutoML_Comparison_Report.md",
        "Complete_AutoML_Comparison.md"
    ]
    
    # Check which library is available
    available_lib = check_and_install_libraries()
    
    # Try to import markdown for HTML conversion
    try:
        import markdown
        use_html_method = True
    except ImportError:
        use_html_method = False
        print("Markdown library not found, trying alternative methods...")
    
    # Convert each file
    for md_file in md_files:
        if not os.path.exists(md_file):
            print(f"⚠️  File not found: {md_file}")
            continue
        
        pdf_file = md_file.replace('.md', '.pdf')
        
        try:
            if use_html_method:
                convert_with_html_intermediate(md_file, pdf_file)
            elif available_lib == 'markdown2pdf':
                convert_with_markdown2pdf(md_file, pdf_file)
            elif available_lib == 'md2pdf':
                convert_with_md2pdf(md_file, pdf_file)
            elif available_lib == 'fpdf2':
                convert_with_fpdf(md_file, pdf_file)
            else:
                # Try FPDF as last resort
                try:
                    from fpdf import FPDF
                    convert_with_fpdf(md_file, pdf_file)
                except:
                    print(f"❌ Could not convert {md_file} - no suitable PDF library found")
                    print("   Please install one of: markdown2pdf, fpdf2, weasyprint")
        except Exception as e:
            print(f"❌ Error converting {md_file}: {e}")
    
    print("\n" + "="*50)
    print("Conversion complete!")
    print("If PDF files were not created, HTML files have been generated.")
    print("You can open the HTML files in a browser and print to PDF.")

if __name__ == "__main__":
    main()