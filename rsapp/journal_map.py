"""Report cartography for metric, north-up analysis grids."""
import math

import numpy as np
from matplotlib import rc_context
from matplotlib.colors import BoundaryNorm, ListedColormap, LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter


STYLE = {'font.family': ['Times New Roman', 'SimSun', 'DejaVu Sans'],
         'font.size': 10, 'pdf.fonttype': 42, 'axes.linewidth': .55,
         'axes.unicode_minus': False, 'xtick.major.width': .5, 'ytick.major.width': .5}


def metric_panel(ax, extent):
    x0, x1, y0, y1 = extent
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect('equal')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10], prune='both'))
        axis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x/1000:g}'))
    ax.tick_params(labelsize=8, length=2.5, pad=2)
    ax.text(.95, .96, 'N', transform=ax.transAxes, ha='center', va='top', fontsize=10,
            bbox=dict(facecolor='white', edgecolor='none', pad=1))
    ax.annotate('', xy=(.95,.925), xytext=(.95,.85), xycoords='axes fraction',
                arrowprops=dict(arrowstyle='-|>', facecolor='#32383a', linewidth=.7))
    span=(x1-x0)*.21
    power=10**math.floor(math.log10(span))
    length=max(v*power for v in (1,2,5,10) if v*power<=span)
    frac=length/(x1-x0)
    ax.text(.034,.057,f'{length/1000:g} km',transform=ax.transAxes,fontsize=8,
            bbox=dict(facecolor='white',edgecolor='none',pad=.5))
    for k, color in enumerate(('#252525','white')):
        ax.add_patch(Rectangle((.035+k*frac/2,.036),frac/2,.009,
                     transform=ax.transAxes,facecolor=color,edgecolor='#252525',lw=.55))


def factor_map(data, valid, profile, title, names=None, colors=None, unit='', limits=None):
    with rc_context(STYLE):
        fig=Figure(figsize=(6.5,7.4),facecolor='white')
        # A single outer frame encloses the map and the reserved lower-left legend.
        fig.add_artist(Rectangle((.018,.018),.964,.964,transform=fig.transFigure,
                                 fill=False,edgecolor='#697274',lw=.55))
        ax=fig.add_axes([.115,.225,.81,.725])
        rr,cc=np.where(valid)
        rows=slice(rr.min(),rr.max()+1)
        cols=slice(cc.min(),cc.max()+1)
        tf=profile['transform']
        x0,y1=tf*(cols.start,rows.start)
        x1,y0=tf*(cols.stop,rows.stop)
        extent=(x0,x1,y0,y1)
        if names:
            ids=list(names)
            opts=dict(cmap=ListedColormap(colors),
                      norm=BoundaryNorm(np.r_[np.asarray(ids)-.5,ids[-1]+.5],len(ids)))
        else:
            cmap=('RdBu_r' if 'TPI' in title else 'YlOrBr' if '坡度' in title else
                  'Blues_r' if '距' in title else LinearSegmentedColormap.from_list(
                      'elevation',['#c6dfbd','#e5e6b5','#e0c995','#a98860']))
            opts=dict(cmap=cmap)
            if limits: opts.update(vmin=limits[0],vmax=limits[1])
        values=np.ma.masked_where(~valid[rows,cols],data[rows,cols])
        im=ax.imshow(values,extent=extent,interpolation='nearest',**opts)
        metric_panel(ax,extent)
        ax.set_xlabel('东向坐标 / km',fontsize=9)
        ax.set_ylabel('北向坐标 / km',fontsize=9)
        if names:
            fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(colors,names.values())],
                       loc='lower left',bbox_to_anchor=(.075,.045),ncol=2,frameon=False,
                       handlelength=1.2,labelspacing=.5,fontsize=10)
        else:
            cax=fig.add_axes([.12,.086,.54,.019])
            cb=fig.colorbar(im,cax=cax,orientation='horizontal',extend='both' if limits else 'neither')
            cb.ax.tick_params(labelsize=9,length=2)
            fig.text(.12,.127,title.split(' ',1)[-1]+'（'+unit+'）' if not unit.startswith('高程') else unit,
                     fontsize=10)
        return fig
