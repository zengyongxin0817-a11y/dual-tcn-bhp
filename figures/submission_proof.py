"""Apply publication typography to the frozen vector figures, without rebuilding the experiment.

Run after render.py draw, or pass a directory of the original FigNN.pdf files.
No predictions, samples, or error statistics are read or recomputed. The input PDFs
must be the original Matplotlib output, not an already processed proof.
"""
import argparse
import re
from pathlib import Path
import fitz

TARGETS = (6, 8, 9, 10, 11, 12, 13)
SIZES = {6: 124, 8: 86, 9: 51, 10: 82, 11: 118, 12: 64, 13: 68}
TX = re.compile(rb'q\s+([0-9.-]+) ([0-9.-]+) ([0-9.-]+) ([0-9.-]+) ([0-9.-]+) ([0-9.-]+) cm\s+BT\s+/F(\d) ([0-9.]+) Tf')
MM = 72 / 25.4


def recolor_matrix(s):
    # Soften diagonal fills and lighten the rules. Keep the original palette and counts.
    for old, new in [
        (b'0.8784313725 0.9176470588 0.9647058824', b'0.93 0.952 0.978'),
        (b'0.9803921569 0.8941176471 0.8901960784', b'0.99 0.94 0.938'),
        (b'0.0901960784 0.3098039216 0.6470588235', b'0.145 0.355 0.652'),
        (b'0.6274509804 0.1058823529 0.1568627451', b'0.68 0.202 0.242'),
    ]:
        s = re.sub(rb'\s+'.join(old.split()), new, s)
    s = s.replace(b'0.48 w', b'0.34 w').replace(b'0.36 w', b'0.30 w')
    bars = re.compile(rb'(0.30 w.*?\n\n)([\d.]+) ([\d.]+) m\n([\d.]+) [\d.]+ l\n[\d.]+ ([\d.]+) l\n[\d.]+ [\d.]+ l\nh\n\nB', re.S)
    def bar(m):
        x, hi, right, lo = map(float, m.groups()[1:])
        hi, lo = hi - 1.25, lo + 1.25
        return m[1] + f'{x} {hi} m\n{right} {hi} l\n{right} {lo} l\n{x} {lo} l\nh\n\nB'.encode()
    s, count = bars.subn(bar, s)
    assert count == 12
    return s


def panel_spacing(s):
    # Move each complete panel as a unit. No shift of a point relative to its axes.
    roots = list(re.finditer(rb'(?m)^(?:Q q /A1 gs 1 g 0 j 0 w 0 G 1 g\n\n|/A1 gs 0 G\n\n)(?=[0-9.]+ [0-9.]+ m\n)', s))
    assert len(roots) == 6
    cuts = [m.start() + (2 if i else 0) for i,m in enumerate(roots)]
    # The final group ends with the axes, before the figure headings.
    cuts.append(s.rindex(b'\nQ q', roots[-1].start(), s.index(b'/F2 9.3 Tf')) + 3)
    if cuts[-1] <= cuts[-2] or b'0.85 w' not in s[cuts[-2]:cuts[-1]]:
        raise ValueError("Unexpected Fig. 13 panel structure")
    out = s[:cuts[0]]
    for i, (start, end) in enumerate(zip(cuts, cuts[1:])):
        part = s[start:end]
        dx = (-2.6, 1.7, 0, -2.6, 1.7, 0)[i]
        dy = -3.5 if i in (2, 5) else 0
        out += f'1 0 0 1 {dx} {dy} cm\n'.encode()+part
        out += f'1 0 0 1 {-dx} {-dy} cm\n'.encode()
    return out+s[cuts[-1]:]


def refine_bars(s):
    # Only the cap height and marker size change. Both uncertainty endpoints are retained.
    cap = re.compile(rb'(0\.86 w[^B]*?\n)([\d.]+) ([\d.]+) m\n\2 ([\d.]+) l(\n\nB)')
    def reduce_cap(m):
        middle = (float(m[3])+float(m[4]))/2
        return m[1]+m[2]+f' {middle-1.55:.6f} m\n'.encode()+m[2]+f' {middle+1.55:.6f} l'.encode()+m[5]
    s, count = cap.subn(reduce_cap, s)
    assert count == 64, count
    s = s.replace(b'0.86 w',b'0.70 w').replace(b'1.03 w',b'0.82 w').replace(b'1.03\nw',b'0.82\nw')
    points = re.compile(rb'(0\.85 w[^B]*?\n\n)([0-9. ]+ m\n(?:[0-9. ]+ [cl]\n)+h\n\nB)')
    def marker(m):
        values = list(map(float,re.findall(rb'[\d.]+',m[2])))
        xs,ys = values[::2], values[1::2]
        x,y = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
        scale = .79 if y > 200 else .87
        return m[1]+f'q {scale} 0 0 {scale} {x*(1-scale):.8f} {y*(1-scale):.8f} cm\n'.encode()+m[2]+b'\nQ'
    s, count = points.subn(marker,s)
    assert count == 38, count
    return s


def resize_text(s, page, num):
    spans = page.get_texttrace()
    assert len(spans) == SIZES[num] == len(list(TX.finditer(s)))
    count = 0
    def change(m):
        nonlocal count
        i = count
        count += 1
        v = spans[i]
        label = ''.join(chr(c[0]) for c in v['chars'])
        size = old = float(m[8])
        x, y = float(m[5]), float(m[6])
        font = m[7]
        anchor, dx, dy = .5, 0, 0
        if num == 6:
            size = max(size, 8.9)
            if i in (13, 43, 78, 105):
                size, anchor = 9.05, 1
            elif i in (27, 28, 29, 30):
                anchor = 0
                size = 8.8
                dy = (2.7 if i in (27,29) else .4) + 92
                dx = 2.1 if i >= 29 else 0
                if i==28:
                    dx=-1.5
            elif i in (49, 50, 51):
                anchor, dx = 0, -1
            elif i == 52:
                anchor, dx, dy = 0, 0, -.5
            elif i == 53:
                anchor, dx, dy = 0, -1.8, -0.8
            elif i == 106:
                dy = -1.1
            elif float(m[1]) == 0:
                dx = -2
            elif x < 42 or 255 < x < 294:
                anchor = 1
            elif v['bbox'][1] > 200 and label.startswith('Time'):
                dy = -1
        elif num == 10:
            size = max(size, 8.55)
            if i in (7,8,49,50):
                anchor = 1
                size = 8.55 if i in (7,49) else 9.1
            elif i in (9,10,11,12,56,57,58,59):
                anchor = 0
                dx = -10.5 if i < 50 else -7
                dy = (1.5 - (i-9)*1.4) if i < 50 else (3.2 - (i-56)*1.55)
            elif i in (17,51):
                size, anchor = 9, 1
            elif i in (26,27,28,29,30,68,69,70,71,72):
                anchor = 1
            elif 31 <= i <= 43 or 73 <= i <= 77:
                size, dy = 8.65, .3
                if i in (35,40,43):
                    size = 8.55
                    if i == 40:
                        dx = -18.8
                elif i in (32,34,37,39,42):
                    anchor = 1
                else:
                    anchor = 0
            elif float(m[1]) == 0:
                dx = -1
            elif x < 48 or 255 < x < 292:
                anchor = 1
        elif num == 11:
            size = max(size, 8.5)
            if i < 26:
                font = b'1'
                size = 9
            elif 29 <= i <= 43:
                size = 8.45
            elif i in (46,48,50,60,62,64,66):
                font = b'1'
            if i in (45,59):
                anchor = 1
            elif x < 35 or 251 < x < 300:
                anchor = 0
            if 44 <= i <= 57 or i < 8:
                dy = 2.2
            elif 58 <= i <= 75 or 8 <= i < 26:
                dy = -1.0
            if i in (76,115,116,117):
                dy = -2
            if i in (78,79,97,98):
                dy = 1
            if i in (47,61):
                dy -= 1.6
            if i in (53,54,56,57,69,70,71,73,74,75):
                dy += .8
            if i in (49,51,63,65,67):
                dy -= 1.2
            if i in (48,50,62,64,66):
                dy += 1.2
        elif num == 13:
            size = max(size,8.45)
            if i in (58,62):
                dx = -2.6
            if i in (59,63):
                dx = 1.7
            if i in (65,66,67):
                size = 8.6
            if i in (60,64):
                dy = -1.5
        elif num == 8:
            if old < 8.25:
                size = 8.35
                anchor = 0
        elif num == 9:
            if old < 8.1:
                size, anchor = 8.25, 0
        elif num == 12:
            if old < 8.35:
                size = 8.4
                if 'Epoch' in label or 'updates' in label or 'Mean and range' in label:
                    anchor = 0
        if size == old and dx == dy == 0 and font == m[7]:
            return m[0]
        distance = (v['bbox'][2] - v['bbox'][0]) if m[1] == b'1' else v['bbox'][3]-v['bbox'][1]
        delta = -distance * (size/old-1) * anchor
        if m[1] == b'1':
            x += delta
            y -= (size-old)*.30
        else:
            y += delta
            x += (size-old)*.30
        color = b'0.13 0.24 0.41 rg\n' if num==10 and i==40 else b''
        return (b'q\n'+color+b' '.join(m.groups()[:4])+f' {x+dx:.9f} {y+dy:.9f} cm\nBT\n/F'.encode()+font+f' {size:g} Tf'.encode())
    return TX.sub(change,s)


def shift_key(s, left, right, y0, y1, dx, dy):
    # Move only the legend samples, leaving all plots and intervals intact.
    pat = re.compile(rb'(?m)^((?:[\d.]+ [\d.]+ [ml]\n){2,5})')
    def move(m):
        nums = list(map(float,re.findall(rb'[\d.]+',m[0])))
        xs,ys = nums[::2],nums[1::2]
        if not (left <= min(xs) and max(xs) <= right and y0 <= min(ys) and max(ys) <= y1):
            return m[0]
        return b''.join(f'{x+dx:.6f} {y+dy:.6f} {op}\n'.encode() for x,y,op in zip(xs,ys,re.findall('[ml]',m[0].decode())))
    return pat.sub(move,s)


def render(source, output, num, font):
    d = fitz.open(source / f'Fig{num:02}.pdf')
    p = d[0]
    assert len(p.get_contents()) == 1 and not p.get_images()
    info = p.get_contents()[0]
    s = d.xref_stream(info)
    before = sorted(''.join(chr(c[0]) for c in v['chars']) for v in p.get_texttrace())
    s = resize_text(s, p, num)
    if num == 6:
        s = shift_key(s,47,62,272,276,0,94.7)
        s = shift_key(s,47,62,265,268,0,92.4)
        s = shift_key(s,106,121,272,276,2.1,94.7)
        s = shift_key(s,106,121,263,271,2.1,92.4)
    if num == 10:
        for j,y in enumerate([59.2,67.2,75.3,83.3]):
            s = shift_key(s,158,176.5,402.52-y-3,402.52-y+3,-10.5,1.5-j*1.4)
        for j,y in enumerate([212.7,220.7,228.7,236.8]):
            s = shift_key(s,421.5,440,402.52-y-3,402.52-y+3,-7,3.2-j*1.55)
        # Only the first four samples, not the underlying traces.
        for y in [59.2,67.2,75.3,83.3]:
            center=402.52-y
            def shorten(m):
                yy=float(m[1])
                if abs(yy-center)<3.1:
                    return b'151.4 '+m[1]+b' '+m[2]
                return m[0]
            s=re.sub(rb'(?m)^147\.7\d+ ([\d.]+) ([ml])',shorten,s)
    if num == 11:
        s = recolor_matrix(s)
        s = shift_key(s,310,474,142,153,0,-2)
        # Additional whitespace between the two reservoir matrices.
        roots = list(re.finditer(rb'(?:/A1 gs 0 G|/A1 gs 1 g 0 j 0 w 0 G 1 g)\n\n',s))
        assert len(roots)==5
        for i,delta in [(2,-1.0),(0,2.2)]:
            left=roots[i].start()
            end=roots[i+2].start()
            s=s[:left]+f'q 1 0 0 1 0 {delta} cm\n'.encode()+s[left:end]+b'Q\n'+s[end:]
    if num == 13:
        s = panel_spacing(refine_bars(s))
    d.update_stream(info,s)
    p = d.reload_page(p)
    if num == 10:
        # The last seed-29 interval is too short to hold its day label at print size.
        # The leader points to the unchanged left edge of the dark bar.
        p.draw_line((236.7,325.4),(240.8,325.4),color=(.13,.24,.41),width=.58)
        p.draw_line((238.7,324.25),(240.8,325.4),color=(.13,.24,.41),width=.58)
        p.draw_line((238.7,326.55),(240.8,325.4),color=(.13,.24,.41),width=.58)
    if num == 6:
        for x, lo, hi in [(15,800,4020),(104,850,3170)]:
            y=(8+38*(hi-1000)/(hi-lo))*MM
            if x == 15:
                p.draw_line((x*MM,y),((x+52)*MM,y),color=(.32,)*3,width=.62,dashes='[2 2] 0')
                p.insert_text((x*MM+5,y-2.8),'Minimum BHP',fontname='TNRProof',fontfile=str(font),fontsize=8.9)
            else:
                p.insert_text(((x+42)*MM,y-4.3),'Minimum BHP',fontname='TNRProof',fontfile=str(font),fontsize=8.9)
        d.subset_fonts()
        before += ['Minimum\xa0BHP']*2
    d.set_metadata({'title':f'Figure {num}'})
    d.del_xml_metadata()
    path = output / f'Fig{num:02}.pdf'
    d.save(path, garbage=4,deflate=True)
    d.close()
    with fitz.open(path) as check:
        p=check[0]
        after=sorted(''.join(chr(c[0]) for c in v['chars']) for v in p.get_texttrace())
        assert sorted(before)==after, (num,set(before)-set(after),set(after)-set(before))
        assert not p.get_images() and all('TimesNewRoman' in f[3].replace(' ','') for f in p.get_fonts())
        assert all(p.rect.contains(fitz.Rect(w[:4])) for w in p.get_text('words'))
        print(f'Fig. {num}: {len(after)} labels checked, {len(p.get_drawings())} paths')
        p.get_pixmap(dpi=600).save(output / f'Fig{num:02}.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--font',type=Path,required=True,help='Licensed Times New Roman regular font file')
    args=parser.parse_args()
    assert args.source.resolve()!=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    for num in TARGETS:
        render(args.source,args.output,num,args.font)


if __name__=='__main__':
    main()
