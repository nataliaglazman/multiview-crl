"""Audit the score tables from parts A to E and draw the factor comparison."""
import csv

import numpy as np

from paired455 import OUT, write


def table(file, **filters):
    with (OUT / (file + '.csv')).open() as stream:
        return [r for r in csv.DictReader(stream)
                if all(r[k] == str(v) for k, v in filters.items())]


def means(rows, keys):
    return np.mean([[float(r[k]) for k in keys] for r in rows], axis=0)


def checks():
    files = ('null', 'follow_null', 'bridge_null', 'copies_null', 'sensitivity_null')
    all_nulls = [row for name in files for row in table(name)]
    rates = np.array([[float(r[k]) for k in ('T1','FLAIR','minimum','pool','both')]
                      for r in all_nulls])
    assert rates[:, :4].min() >= .035 and rates.max() <= .065
    print('Checks',len(rates),'marginal and joint', rates[:, :4].min(), rates[:, :4].max())
    values = []
    for bank in ('U', 'U2'):
        for n in (1000, 272):
            for test in ('both', 'minimum', 'pool'):
                for method in ('C', 'AE', 'softC', 'mixed', 'equalPC', 'max128', 'max256'):
                    filters = dict(bank=bank, n=n, test=test, method=method)
                    row = filters.copy()
                    for target in ('own', 'full'):
                        subset = table('sensitivity', **filters, target=target)
                        assert {r['pair'] for r in subset} == {'6', '7'} and len(subset) == 2
                        row[target], row['six_'+target], row['lowest_'+target] = means(
                            subset, ['avg', 'six', 'lowest'])
                    row['worse'] = min(row['own'], row['full'])
                    values.append(row)
    write('samples.csv', values)
    for test in ('both','minimum'):
        for bank in ('U','U2'):
            for n in (1000,272):
                v = {q['method']:q['worse'] for q in values
                     if (q['bank'], q['n'], q['test']) == (bank,n,test)}
                print(bank,n,test,'mixed vs better single, max128 vs mixed',
                      round(v['mixed'] - max(v['AE'],v['C']),4),
                      round(v['max128'] - v['mixed'],4))


def readings():
    all_rows = table('readings')
    groups = {'C':('C6','C7'), 'AE':('AE6','AE7'), 'mixed':('mixed6','mixed7'),
              'both256':('wide6','wide7'), 'bridge':('bridge6','bridge7'),
              'CC':('CC',), 'AA':('AA',)}
    result = []
    for tag, models in groups.items():
        sub = [r for r in all_rows if r['model'] in models]
        keys = ['avg', 'other7', 'spot']
        assert len(sub) == len(models) * 2
        for scan in ('T1', 'FLAIR', 'both_average'):
            selected = [r for r in sub if r['scan']==scan or scan=='both_average']
            v = means(selected, keys)
            np.testing.assert_allclose(v[0], (v[1]*7+v[2])/8)
            result.append(dict(model=tag, scan=scan, **dict(zip(keys, v))))
            if scan=='both_average':
                print(tag, v.round(4))
    write('reading_means.csv',result)


def plot():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    labels = {'avg':'All eight', 'six':'Six linked measures', 'ventricle':'Ventricle size',
              'burden':'Lesion burden', 'spot':'Small spot', 'thickness':'Thickness',
              'temporal':'Temporal measure', 'sulcal':'Sulcal width',
              'brain':'Brain size', 'lr':'Left–right balance'}
    styles = {'C': ('Contrastive', '#00669a', 'o'), 'AE':('Autoencoder','#c35827','s'),
              'mixed':('Combined at 128 values','#156752','D')}
    fig, axs = plt.subplots(2,2,figsize=(11.5,9),sharey=True)
    fig.subplots_adjust(left=.208, right=.963, top=.81, bottom=.114, hspace=.30, wspace=.12)
    fig.text(.032,.935,'Which associations appear in both scans?',fontsize=21,
             color='#132f44',weight='bold')
    fig.text(.032,.893,'Detection rate for simulated markers with correlation 0.15. Higher is better.',
             fontsize=12,color='#3b5368')
    marks = [Line2D([],[],color=c,ls='',marker=m,ms=7,label=s) for s,c,m in styles.values()]
    fig.legend(handles=marks,loc='upper left',bbox_to_anchor=(.023,.879),frameon=False,
               ncol=3,handletextpad=.25,columnspacing=1.1,fontsize=11)
    twin = []
    for i,n in enumerate((1000,272)):
        for j,(target,title) in enumerate([('own','Unique variation'),('full','Whole measure')]):
            ax = axs[i,j]
            rows = np.arange(len(labels))
            ax.set_ylim(9.5,-.6)
            ax.axhspan(-.5,1.5,color='#e9f1f7',zorder=-2)
            ax.axhspan(7.5,9.5,color='#f2f3f4',zorder=-2)
            ax.set_yticks(rows, list(labels.values()))
            for t in ax.get_yticklabels()[:2]:
                t.set_weight('bold')
            for k,(name,(label,c,m)) in enumerate(styles.items()):
                data = table('sensitivity',bank='U2',method=name,n=n,test='both',target=target)
                v = means(data,list(labels))*100
                ax.scatter(v,rows+.205*(k-1),s=31,color=c,marker=m,linewidths=0)
                twin.append(dict(n=n,signal=target,method=label,**dict(zip(labels,v))))
            ax.set_title(f'{title}  ·  {n:,} people',loc='left',fontsize=12,pad=10,
                         color='#132f44',weight='bold')
            ticks = np.arange(0,101,20) if i==0 else np.arange(0,41,10)
            assert all(max(r[k] for k in labels) < ticks[-1] for r in twin[-3:])
            ax.set_xticks(ticks,[str(t)+'%' for t in ticks])
            ax.set_xlim(-.02*ticks[-1],1.02*ticks[-1])
            ax.tick_params(length=0,pad=7,labelsize=10,colors='#334c60')
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis='x',color='#cdd7de',linewidth=.7)
    fig.text(.032,.043,'Each scan uses a 5% cutoff. Means over two training runs in sample U2. The horizontal scale changes by row.',
             color='#365269',fontsize=10)
    fig.text(.032,.020,'The six linked measures exclude the grey rows. Their separate analysis was exploratory.',
             color='#365269',fontsize=10)
    fig.savefig(OUT/'factors.png',dpi=165)
    plt.close(fig)
    write('factors.csv',twin)


if __name__ == '__main__':
    checks()
    plot()
    if (OUT / 'readings.csv').exists():
        readings()
