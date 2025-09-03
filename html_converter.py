#!/usr/bin/env python3
"""
Convert markdown files to well-formatted HTML that can be printed to PDF from browser
"""

import os
import markdown

def convert_md_to_html(md_file):
    """Convert markdown file to styled HTML"""
    try:
        # Read markdown content
        with open(md_file, 'r', encoding='utf-8') as f:
            md_content = f.read()
        
        # Convert markdown to HTML
        html_content = markdown.markdown(
            md_content, 
            extensions=['tables', 'fenced_code', 'codehilite', 'toc']
        )
        
        # Enhanced CSS styling for professional PDF output
        html_with_style = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <title>{os.path.basename(md_file).replace('.md', '')}</title>
            <style>
                @page {{
                    size: A4;
                    margin: 2cm;
                }}
                
                @media print {{
                    body {{ 
                        font-size: 11pt; 
                        line-height: 1.4;
                    }}
                    h1 {{ 
                        font-size: 20pt; 
                        page-break-before: avoid;
                        page-break-after: avoid;
                    }}
                    h2 {{ 
                        font-size: 16pt; 
                        page-break-before: avoid;
                        page-break-after: avoid;
                    }}
                    h3 {{ 
                        font-size: 13pt; 
                        page-break-before: avoid;
                        page-break-after: avoid;
                    }}
                    table {{ 
                        page-break-inside: avoid; 
                        font-size: 9pt;
                    }}
                    tr {{ page-break-inside: avoid; }}
                    pre {{ 
                        page-break-inside: avoid; 
                        font-size: 8pt;
                    }}
                    .no-print {{ display: none; }}
                }}
                
                body {{ 
                    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; 
                    line-height: 1.6; 
                    font-size: 12pt;
                    color: #333;
                    max-width: 1000px;
                    margin: 0 auto;
                    padding: 20px;
                    background: white;
                }}
                
                h1 {{ 
                    color: #1a365d; 
                    border-bottom: 3px solid #3182ce; 
                    padding-bottom: 12px; 
                    margin-top: 40px;
                    margin-bottom: 24px;
                    font-size: 28px;
                    font-weight: 700;
                }}
                
                h2 {{ 
                    color: #2d3748; 
                    margin-top: 32px; 
                    margin-bottom: 16px;
                    font-size: 22px;
                    font-weight: 600;
                    border-bottom: 2px solid #e2e8f0;
                    padding-bottom: 8px;
                }}
                
                h3 {{ 
                    color: #4a5568; 
                    margin-top: 24px;
                    margin-bottom: 12px;
                    font-size: 18px;
                    font-weight: 600;
                }}
                
                h4 {{
                    color: #718096;
                    margin-top: 20px;
                    margin-bottom: 10px;
                    font-size: 16px;
                    font-weight: 600;
                }}
                
                table {{ 
                    border-collapse: collapse; 
                    width: 100%; 
                    margin: 20px 0;
                    font-size: 11px;
                    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
                }}
                
                th, td {{ 
                    border: 1px solid #cbd5e0; 
                    padding: 10px 8px; 
                    text-align: left;
                    vertical-align: top;
                }}
                
                th {{ 
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    font-weight: 600;
                    font-size: 11px;
                    text-transform: uppercase;
                    letter-spacing: 0.5px;
                }}
                
                tr:nth-child(even) {{
                    background-color: #f7fafc;
                }}
                
                tr:hover {{
                    background-color: #edf2f7;
                }}
                
                code {{ 
                    background-color: #2d3748; 
                    color: #e2e8f0;
                    padding: 3px 6px; 
                    border-radius: 4px;
                    font-family: 'SF Mono', Monaco, 'Cascadia Code', 'Roboto Mono', Consolas, 'Courier New', monospace;
                    font-size: 11px;
                }}
                
                pre {{ 
                    background-color: #2d3748; 
                    color: #e2e8f0;
                    padding: 16px; 
                    border-radius: 8px;
                    overflow-x: auto;
                    font-family: 'SF Mono', Monaco, 'Cascadia Code', 'Roboto Mono', Consolas, 'Courier New', monospace;
                    font-size: 11px;
                    line-height: 1.5;
                    border-left: 4px solid #3182ce;
                }}
                
                pre code {{
                    background: transparent;
                    padding: 0;
                    font-size: 11px;
                }}
                
                strong, b {{ 
                    font-weight: 700; 
                    color: #1a365d; 
                }}
                
                em, i {{ 
                    font-style: italic; 
                    color: #4a5568;
                }}
                
                ul, ol {{ 
                    margin-left: 20px; 
                    margin-bottom: 16px;
                    padding-left: 8px;
                }}
                
                li {{
                    margin-bottom: 8px;
                    line-height: 1.5;
                }}
                
                blockquote {{ 
                    border-left: 4px solid #3182ce; 
                    padding-left: 20px; 
                    margin: 20px 0;
                    color: #4a5568;
                    font-style: italic;
                    background-color: #f7fafc;
                    padding: 16px 20px;
                    border-radius: 0 8px 8px 0;
                }}
                
                /* Special styling for comparison elements */
                .winner {{ 
                    color: #38a169; 
                    font-weight: 700; 
                    background-color: #f0fff4;
                    padding: 2px 6px;
                    border-radius: 4px;
                }}
                
                .score {{ 
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white; 
                    padding: 4px 8px; 
                    border-radius: 16px; 
                    font-weight: 600;
                    font-size: 10px;
                    display: inline-block;
                }}
                
                /* Checkmark and status indicators */
                .checkmark, .check {{ color: #38a169; font-weight: bold; }}
                .cross, .no {{ color: #e53e3e; font-weight: bold; }}
                .warning, .maybe {{ color: #d69e2e; font-weight: bold; }}
                
                /* Medal emojis styling */
                .medal {{
                    font-size: 18px;
                    margin-right: 8px;
                }}
                
                /* Section dividers */
                hr {{
                    border: none;
                    height: 2px;
                    background: linear-gradient(90deg, transparent, #cbd5e0, transparent);
                    margin: 40px 0;
                }}
                
                /* Print button (hidden in print) */
                .print-button {{
                    position: fixed;
                    top: 20px;
                    right: 20px;
                    background: #3182ce;
                    color: white;
                    border: none;
                    padding: 12px 24px;
                    border-radius: 8px;
                    cursor: pointer;
                    font-weight: 600;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                    z-index: 1000;
                }}
                
                .print-button:hover {{
                    background: #2c5282;
                    box-shadow: 0 6px 8px rgba(0,0,0,0.15);
                }}
                
                @media print {{
                    .print-button {{ display: none; }}
                }}
                
                /* Table of contents styling */
                .toc {{
                    background-color: #f7fafc;
                    border: 1px solid #e2e8f0;
                    border-radius: 8px;
                    padding: 20px;
                    margin: 20px 0;
                }}
                
                .toc h2 {{
                    margin-top: 0;
                    color: #2d3748;
                    border: none;
                    font-size: 18px;
                }}
                
                .toc ul {{
                    list-style-type: none;
                    margin-left: 0;
                }}
                
                .toc a {{
                    color: #3182ce;
                    text-decoration: none;
                }}
                
                .toc a:hover {{
                    text-decoration: underline;
                }}
            </style>
            <script>
                function printToPDF() {{
                    window.print();
                }}
            </script>
        </head>
        <body>
            <button class="print-button no-print" onclick="printToPDF()">🖨️ Print to PDF</button>
            {html_content}
            
            <div class="no-print" style="margin-top: 40px; padding: 20px; background-color: #e6fffa; border: 1px solid #38b2ac; border-radius: 8px;">
                <h3 style="margin-top: 0; color: #234e52;">📄 How to Convert to PDF</h3>
                <ol>
                    <li>Click the "Print to PDF" button above (or press Ctrl/Cmd + P)</li>
                    <li>In the print dialog, select "Save as PDF" or "Microsoft Print to PDF"</li>
                    <li>Choose your destination and save</li>
                </ol>
                <p><strong>Tip:</strong> Use "More settings" to adjust margins and scaling for optimal results.</p>
            </div>
        </body>
        </html>
        """
        
        # Generate HTML file
        html_file = md_file.replace('.md', '.html')
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(html_with_style)
        
        print(f"✅ HTML created: {html_file}")
        return html_file
        
    except Exception as e:
        print(f"❌ Error converting {md_file}: {e}")
        return None

def main():
    """Convert all markdown files to HTML"""
    md_files = [
        "AutoML_Comparison_Report.md",
        "Complete_AutoML_Comparison.md"
    ]
    
    print("🔄 Converting Markdown to HTML...")
    print("=" * 60)
    
    html_files = []
    
    for md_file in md_files:
        if not os.path.exists(md_file):
            print(f"⚠️  File not found: {md_file}")
            continue
            
        print(f"📄 Processing: {md_file}")
        html_file = convert_md_to_html(md_file)
        if html_file:
            html_files.append(html_file)
        print()
    
    print("=" * 60)
    print(f"✅ Conversion complete! {len(html_files)} HTML files created.")
    print()
    
    if html_files:
        print("📋 Created files:")
        for html_file in html_files:
            print(f"   • {html_file}")
        
        print()
        print("🖨️  To convert to PDF:")
        print("   1. Open any HTML file in your web browser")
        print("   2. Click the 'Print to PDF' button or press Ctrl/Cmd + P")
        print("   3. Select 'Save as PDF' in the print dialog")
        print("   4. Save to your desired location")
        print()
        print("💡 The HTML files are styled for optimal PDF printing!")

if __name__ == "__main__":
    main()