"""Local DOCX and PDF export from the same report. No bundled font binaries."""
import io, os, re
from pathlib import Path
from xml.sax.saxutils import escape
from .agents.reporter import to_markdown

def report_lines(state,before=None):
    for line in to_markdown(state,before).splitlines():
        if not line.strip():continue
        if re.fullmatch(r'[|:\- ]+',line):continue
        m=re.match(r'^(#{1,6})\s+(.*)',line)
        if m: level=min(3,len(m.group(1))); line=m.group(2)
        else:level=0
        # Plain text; don't parse arbitrary markup supplied by documents.
        line=re.sub(r'_(Зачем:|Варианты:|Ответ:|Цитата:|Рекомендация:)_',r'\1',line)
        line=line.replace('**','').replace('`','').replace('🔴','').replace('🟠','').replace('🟡','')
        line=''.join(c for c in line if ord(c)>=32 or c=='\t')
        yield level,line

def docx_report(state,before=None):
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    d=Document(); sec=d.sections[0];sec.top_margin=Cm(2);sec.bottom_margin=Cm(2);sec.left_margin=Cm(2.2);sec.right_margin=Cm(2.2)
    normal=d.styles['Normal'];normal.font.name='Arial';normal.font.size=Pt(10);normal.paragraph_format.space_after=Pt(5)
    for i in range(1,4):
        st=d.styles[f'Heading {i}'];st.font.name='Arial';st.font.color.rgb=RGBColor.from_string('173B52')
    sec.header.paragraphs[0].text='SPECGUARD STUDIO  /  AUDIT REPORT'
    sec.footer.paragraphs[0].text='Эвристическая оценка • Проверить перед применением'
    for level,line in report_lines(state,before):
        if level:d.add_heading(line,level=level)
        else:d.add_paragraph(line)
    buf=io.BytesIO();d.save(buf);return buf.getvalue()

def pdf_font():
    candidates=[os.getenv('SPECGUARD_PDF_FONT',''),str(Path(os.getenv('WINDIR','C:/Windows'))/'Fonts'/'arial.ttf'),'/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/System/Library/Fonts/Supplemental/Arial.ttf']
    for f in candidates:
        if f and Path(f).is_file():return f
    raise ValueError('Для PDF задайте SPECGUARD_PDF_FONT: путь к установленному Unicode TTF (например Arial).')

def pdf_report(state,before=None):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    pdfmetrics.registerFont(TTFont('SGUnicode',pdf_font()))
    styles={i:ParagraphStyle('sg'+str(i),fontName='SGUnicode',fontSize={0:9,1:17,2:13,3:11}[i],leading={0:13,1:23,2:18,3:15}[i],spaceAfter=6,spaceBefore=8 if i else 0,textColor=colors.HexColor('#173B52') if i else colors.HexColor('#20252b'),keepWithNext=bool(i),splitLongWords=1) for i in range(4)}
    story=[Paragraph(escape(line),styles[level]) for level,line in report_lines(state,before)]
    def page(canvas,doc):
        canvas.setFont('SGUnicode',8);canvas.setFillColor(colors.HexColor('#526777'));canvas.drawString(42,A4[1]-28,'SPECGUARD STUDIO / AUDIT REPORT');canvas.drawRightString(A4[0]-42,25,str(doc.page))
    out=io.BytesIO();SimpleDocTemplate(out,pagesize=A4,leftMargin=42,rightMargin=42,topMargin=45,bottomMargin=42,title='DocuKit Audit').build(story,onFirstPage=page,onLaterPages=page);return out.getvalue()
