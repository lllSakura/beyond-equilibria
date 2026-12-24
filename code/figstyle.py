import matplotlib as mpl

RC = {"axes.labelsize": 8.0, "axes.linewidth": 0.6, "axes.spines.right": False, "axes.spines.top": False,
      "axes.titlelocation": "left", "axes.titlesize": 8.0, "figure.dpi": 200.0, "font.size": 8.0,
      "legend.fontsize": 7.5, "legend.frameon": False, "lines.linewidth": 1.2, "patch.linewidth": 0.6,
      "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 600.0,
      "xtick.labelsize": 7.0, "xtick.major.size": 3.0, "xtick.major.width": 0.6, "ytick.labelsize": 7.0,
      "ytick.major.size": 3.0, "ytick.major.width": 0.6}
WIDTH_DOUBLE = 7.2
WIDTH_SINGLE = 3.5


def apply():
    mpl.rcdefaults()
    mpl.rcParams.update(RC)
