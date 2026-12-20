from pathlib import Path
import argparse,pickle,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T='Times New Roman'

matplotlib.rcParams.update({'pdf.fonttype':42,'font.family':T,'mathtext.fontset':'custom','mathtext.rm':T,'mathtext.it':T+':italic','mathtext.bf':T+':bold','mathtext.sf':T,'mathtext.cal':T,'mathtext.default':'it','svg.fonttype':'path','svg.hashsalt':'FRP-CFST','axes.unicode_minus':True})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    source=Path(a.source).resolve();output=Path(a.output).resolve();output.mkdir(parents=True,exist_ok=True)
    for p in sorted(source.rglob('*.mpl.pkl')):
        with p.open('rb') as f:fig=pickle.load(f)
        assert all(not ax.get_title() for ax in fig.axes),str(p)
        panel=[t for t in fig.texts if re.fullmatch(r'\([a-z]\)',t.get_text())]
        assert panel and [t.get_text() for t in panel]==['('+chr(97+i)+')' for i in range(len(panel))]
        assert all(t.get_fontweight() in ['bold',700] for t in panel)
        for ax in fig.axes:
            for text in ax.texts:
                if re.fullmatch(r'\([a-z]\)',text.get_text()):assert text.get_fontweight() in ['bold',700]
        rel=p.relative_to(source);name=rel.name[:-8];dest=output/rel.parent;dest.mkdir(parents=True,exist_ok=True)
        fig.savefig(dest/(name+'.pdf'),format='pdf',facecolor='white')
        fig.savefig(dest/(name+'.svg'),format='svg',facecolor='white')
        plt.close(fig)
        print(str(rel))
if __name__=='__main__':main()
