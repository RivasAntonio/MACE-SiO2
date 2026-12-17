"""
Estilo común de las figuras del artículo MACE-SiO2 (diciembre de 2026).

Uso:
    import mace_sio2_style as st
    st.use()                                   # rcParams comunes
    fig, ax = plt.subplots(figsize=(st.W1, 2.6))
    st.series(ax, P, V, 'sio2')                # colores, marcadores y etiquetas de cada modelo
    st.panel_label(ax, 'a')
    st.save(fig, 'F_mi_figura')                # PDF vectorial + PNG a 300 ppp

Reglas: anchura final de una columna W1 o de página W2 (no escalar después en LaTeX),
letra de 7-8 pt a tamaño final, sin títulos dentro de los paneles (van en el pie),
leyenda sin marco, unidades entre paréntesis en los ejes.
"""
import matplotlib.pyplot as plt

# Anchura de la figura a tamaño final (pulgadas): una columna y página completa.
W1, W2 = 3.4, 7.0
W_ESI = 7.2

# Un color y un marcador por modelo, iguales en todas las figuras.
MODELS = {
    'dft':    dict(label=r'DFT (r$^2$SCAN+rVV10)', color='black',   marker='o', open=True, zorder=5),
    'sio2':   dict(label=r'MACE-SiO$_2$',          color='#ff7f0e', marker='o', open=False, zorder=4),
    'dp':     dict(label='DeePMD',                 color='#1f77b4', marker='D', open=False, zorder=3),
    'mp0':    dict(label='MACE-MP-0',              color='#2ca02c', marker='v', open=False, zorder=3),
    'matpes': dict(label=r'MACE-MatPES-r$^2$SCAN', color='#9467bd', marker='s', open=False, zorder=3),
}
ORDER = ['dft', 'sio2', 'dp', 'mp0', 'matpes']

# Tensión de Pulay de la referencia a 700 eV (Métodos del artículo): la presión convergida de una
# estructura DFT relajada a la presión nominal P es P + 0.013 GPa por cada T/1000 A^3 de densidad de red.
PULAY_GPA_PER_FD = 0.013


def framework_density(n_T, volume_A3):
    """Densidad de red en T/1000 A^3 (n_T = número de átomos de Si de la celda)."""
    return 1000.0 * n_T / volume_A3


def dft_converged_pressure(p_nominal_GPa, fd):
    """Presión DFT convergida a partir de la nominal y de la densidad de red de esa misma estructura."""
    return p_nominal_GPa + PULAY_GPA_PER_FD * fd


def use():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'legend.frameon': False,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'axes.spines.top': True, 'axes.spines.right': True, 'axes.grid': False,
        'lines.linewidth': 1.2, 'lines.markersize': 4.5,
        'figure.constrained_layout.use': True,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
    })


def use_esi():
    """ESI styling matching Figure S14 (S_energy_vs_fd_pressures_941)."""
    use()
    plt.rcParams.update({
        'axes.grid': False,
        'grid.color': '0.92',
        'grid.linewidth': 0.5,
        'axes.axisbelow': True,
    })


def style(model, **kw):
    """Argumentos de plot() para un modelo: marcador relleno con borde blanco, o hueco para la DFT."""
    m = MODELS[model]
    d = dict(color=m['color'], marker=m['marker'], label=m['label'], zorder=m['zorder'],
             markeredgewidth=0.8)
    if m['open']:
        d.update(markerfacecolor='white', markeredgecolor=m['color'])
    else:
        d.update(markerfacecolor=m['color'], markeredgecolor='white')
    d.update(kw)
    return d


def series(ax, x, y, model, line=True, **kw):
    """Serie de un modelo (línea + marcadores). line=False: solo marcadores."""
    return ax.plot(x, y, '-' if line else 'none', **style(model, **kw))


def panel_label(ax, letter, x=-0.16, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def legend_top(fig, axes, models=None, ncol=None):
    """Una sola leyenda encima de todos los paneles, con los modelos en el orden fijo."""
    models = models or [m for m in ORDER if m != 'matpes']
    handles = [plt.Line2D([], [], linestyle='none' if MODELS[m]['open'] else '-', **style(m)) for m in models]
    kw = dict(handles=handles, ncol=ncol or len(models), handletextpad=0.4, columnspacing=1.2)
    try:                                   # matplotlib >= 3.7 con constrained_layout
        fig.legend(loc='outside upper center', **kw)
    except ValueError:                     # versiones anteriores
        fig.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), **kw)


def save(fig, name, eps=False):
    fig.savefig(name + '.pdf')
    fig.savefig(name + '.png', dpi=300)
    if eps:
        fig.savefig(name + '.eps')
