#!/usr/bin/env python3
"""
Simple markdown to PDF converter using weasyprint
"""

import os
import sys

def convert_md_to_pdf(md_file):
    """Convert markdown file to PDF"""
    try:
        # Try using markdown library
        import markdown
        import weasyprint
        
        # Read markdown content
        with open(md_file, 'r', encoding='utf-8') as f:
            md_content = f.read()
        
        # Convert markdown to HTML
        html_content = markdown.markdown(
            md_content, 
            extensions=['tables', 'fenced_code', 'codehilite', 'toc']
        )
        
        # Add CSS styling for better PDF formatting
        html_with_style = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <style>
                @page {{
                    size: A4;
                    margin: 2cm;
                }}
                body {{ 
                    font-family: 'DejaVu Sans', Arial, sans-serif; 
                    line-height: 1.6; 
                    font-size: 11pt;
                    color: #333;
                }}
                h1 {{ 
                    color: #2c3e50; 
                    border-bottom: 3px solid #3498db; 
                    padding-bottom: 10px; 
                    page-break-before: auto;
                    font-size: 24pt;
                    margin-top: 30pt;
                }}
                h2 {{ 
                    color: #34495e; 
                    margin-top: 25pt; 
                    margin-bottom: 15pt;
                    font-size: 18pt;
                    border-bottom: 1px solid #bdc3c7;
                    padding-bottom: 5pt;
                }}
                h3 {{ 
                    color: #7f8c8d; 
                    margin-top: 20pt;
                    font-size: 14pt;
                }}
                table {{ 
                    border-collapse: collapse; 
                    width: 100%; 
                    margin: 15pt 0;
                    font-size: 10pt;
                }}
                th, td {{ 
                    border: 1px solid #bdc3c7; 
                    padding: 8pt; 
                    text-align: left;
                    vertical-align: top;
                }}
                th {{ 
                    background-color: #ecf0f1; 
                    font-weight: bold;
                    color: #2c3e50;
                }}
                tr:nth-child(even) {{
                    background-color: #f8f9fa;
                }}
                code {{ 
                    background-color: #f4f4f4; 
                    padding: 2pt 4pt; 
                    border-radius: 3pt;
                    font-family: 'Courier New', monospace;
                    font-size: 9pt;
                }}
                pre {{ 
                    background-color: #2c3e50; 
                    color: #ecf0f1;
                    padding: 10pt; 
                    border-radius: 5pt;
                    overflow-x: auto;
                    font-family: 'Courier New', monospace;
                    font-size: 9pt;
                }}
                strong {{ 
                    font-weight: bold; 
                    color: #2c3e50; 
                }}
                em {{ 
                    font-style: italic; 
                    color: #7f8c8d;
                }}
                ul, ol {{ 
                    margin-left: 20pt; 
                    margin-bottom: 10pt;
                }}
                li {{
                    margin-bottom: 5pt;
                }}
                blockquote {{ 
                    border-left: 4pt solid #3498db; 
                    padding-left: 15pt; 
                    margin-left: 0;
                    color: #7f8c8d;
                    font-style: italic;
                }}
                .winner {{ color: #27ae60; font-weight: bold; }}
                .score {{ 
                    background-color: #3498db; 
                    color: white; 
                    padding: 2pt 6pt; 
                    border-radius: 3pt; 
                }}
                /* Emoji-like symbols for checkmarks */
                .checkmark {{ color: #27ae60; }}
                .cross {{ color: #e74c3c; }}
                .warning {{ color: #f39c12; }}
            </style>
        </head>
        <body>
            {html_content}
        </body>
        </html>
        """
        
        # Convert HTML to PDF
        pdf_file = md_file.replace('.md', '.pdf')
        
        # Configure weasyprint
        html_doc = weasyprint.HTML(string=html_with_style)
        html_doc.write_pdf(pdf_file)
        
        print(f"✅ Successfully converted: {md_file} -> {pdf_file}")
        return True
        
    except ImportError as e:
        print(f"❌ Required libraries not installed: {e}")
        return False
    except Exception as e:
        print(f"❌ Error converting {md_file}: {e}")
        return False

def main():
    """Convert all markdown files to PDF"""
    md_files = [
        "AutoML_Comparison_Report.md",
        "Complete_AutoML_Comparison.md"
    ]
    
    print("Starting PDF conversion...")
    print("=" * 50)
    
    success_count = 0
    total_count = len(md_files)
    
    for md_file in md_files:
        if not os.path.exists(md_file):
            print(f"⚠️  File not found: {md_file}")
            continue
            
        print(f"Converting: {md_file}")
        if convert_md_to_pdf(md_file):
            success_count += 1
        print()
    
    print("=" * 50)
    print(f"Conversion complete: {success_count}/{total_count} files converted successfully")
    
    if success_count < total_count:
        print("\nTroubleshooting:")
        print("1. Install required libraries:")
        print("   pip install markdown weasyprint")
        print("2. On macOS, you may need:")
        print("   brew install pango")

if __name__ == "__main__":
    main()