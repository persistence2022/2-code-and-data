"""Convert single-page vector plots to EMF with glyph outlines, using PyMuPDF."""
import argparse
import collections
import functools
from pathlib import Path
import re
import struct
from xml.etree import ElementTree as ET
import pymupdf as pm

S = 32
RX = re.compile(r'[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')
P = lambda *args: struct.pack('<'+'I'*len(args),*[int(v) & 0xffffffff for v in args])


def tag(el):
    return el.tag.rsplit('}',1)[-1]


def mat(el):
    t=el.get('transform','matrix(1,0,0,1,0,0)')
    assert t.startswith('matrix(')
    return tuple(float(v) for v in RX.findall(t[7:-1]))


def color(value, opac):
    assert len(value)==7 and value.startswith('#'), value
    alpha = float(opac)
    return sum(round(255*(1-alpha)+alpha*int(value[i:i+2],16))<<(4*(i-1)) for i in [1,3,5])


@functools.lru_cache(2048)
def commands(d):
    toks = RX.findall(d)
    i=0
    ops=[]
    while i<len(toks):
        if toks[i].isalpha():
            cmd=toks[i]
            i+=1
        if cmd=='Z':
            ops.append(('Z',()))
            continue
        if cmd=='M':
            x,y=map(float,toks[i:i+2])
            i+=2
            ops.append(('M',[(x,y)]))
            cmd='L'
            continue
        if cmd=='C':
            pts=[]
            for j in range(3):
                x,y=map(float,toks[i:i+2])
                i+=2
                pts.append((x,y))
            draw='C'
        else:
            if cmd=='V':
                y=float(toks[i]);i+=1
            elif cmd=='H':
                x=float(toks[i]);i+=1
            else:
                assert cmd=='L',cmd
                x,y=map(float,toks[i:i+2])
                i+=2
            draw,pts='L',[(x,y)]
        if ops[-1][0]==draw:
            ops[-1][1].extend(pts)
        else:
            ops.append((draw,pts))
    return ops


def draw(pdf,out):
    doc=pm.open(pdf)
    assert len(doc)==1
    svg=ET.fromstring(doc[0].get_svg_image(text_as_path=1))
    names={e.attrib['id']:e for e in svg.iter() if 'id' in e.attrib}
    width,height=[float(svg.get(k)) for k in ('width','height')]
    bounds=(0,0,round(width*S)-1,round(height*S)-1)
    frame=(0,0,round(width*2540/72),round(height*2540/72))
    recs=[]
    def emit(code,*data):
        recs.append(P(code,8+4*len(data),*data))
    emit(18,1)
    emit(19,2)
    emit(37,0x80000008)
    emit(37,0x80000005)
    def xy(el):
        a,b,c,d,e,f=mat(el)
        return lambda x,y: (round((x*a+y*c+e)*S),round((x*b+y*d+f)*S))
    def paint(el):
        name=tag(el)
        if name=='defs':
            return
        if name in ['svg','g']:
            clip=el.get('clip-path')
            if clip:
                emit(33)
                p=names[clip[5:-1]][0]
                fn=xy(p)
                pts=[fn(*p) for op,coords in commands(p.get('d')) for p in coords]
                xs,ys=map(set,zip(*pts))
                assert len(xs)==2 and len(ys)==2
                emit(30,min(xs),min(ys),max(xs),max(ys))
            for kid in el:paint(kid)
            if clip:emit(34,-1)
            return
        if name=='use':
            p=names[el.get('{http://www.w3.org/1999/xlink}href')[1:]]
            assert 'transform' not in p.attrib
        elif name=='path':
            p=el
        else:
            raise ValueError(name)
        if not p.get('d'):
            return
        fill=el.get('fill','#000000')
        stroke=el.get('stroke','none')
        ff=fill!='none'
        ss=stroke!='none'
        if not(ff or ss):return
        fn=xy(el)
        if ff:
            emit(39,1,0,color(fill,el.get('fill-opacity',1)),0)
            emit(37,1)
        if ss:
            a,b,c,d,_,_=mat(el)
            unit=S*(a*a+b*b)**0.5
            lw=max(1,round(float(el.get('stroke-width',1))*unit))
            rgb=color(stroke,el.get('stroke-opacity',1))
            cap={'butt':512,'square':256,'round':0}[el.get('stroke-linecap','butt')]
            join={'miter':8192,'bevel':4096,'round':0}[el.get('stroke-linejoin','miter')]
            dash=[max(1,round(float(v)*unit)) for v in RX.findall(el.get('stroke-dasharray',''))]
            assert float(el.get('stroke-dashoffset',0))==0
            style=65536+cap+join+(7 if dash else 0)
            n=52+4*len(dash)
            emit(95,2,n,0,n,0,style,lw,0,rgb,0,len(dash),*dash)
            emit(37,2)
        emit(59)
        for op,coords in commands(p.get('d')):
            if op=='Z':
                emit(61)
            elif op=='M':
                emit(27,*fn(*coords[0]))
            else:
                assert op in ('L','C')
                points=[v for point in coords for v in fn(*point)]
                emit(5 if op=='C' else 6,*bounds,len(coords),*points)
        emit(60)
        emit(63 if ff and ss else 62 if ff else 64,*bounds)
        if ss:
            emit(37,0x80000008)
            emit(40,2)
        if ff:
            emit(37,0x80000005)
            emit(40,1)
    paint(svg)
    emit(14,0,0,20)
    body=b''.join(recs)
    header=P(1,108,*bounds,*frame,0x464d4520,0x10000,len(body)+108,len(recs)+1,3,
             0,0,0,720*S,720*S,254,254,0,0,0,254000,254000)
    assert len(header)==108
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_bytes(header+body)
    print(pdf.name, len(recs),len(body),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--include',nargs='*')
    opts=ap.parse_args()
    for pdf in sorted(opts.source.glob('*/*.pdf')):
        if opts.include and pdf.stem.split('_')[0] not in opts.include: continue
        draw(pdf,(opts.output/pdf.relative_to(opts.source)).with_suffix('.emf'))

