SCIENTIFIC ARTWORK

The article contains Figs. 1–12. The supplementary material contains Figs. S1–S23. In Figures, each numbered figure has one editable source and one vector PDF. The graphical abstract has its own directory. This Artwork directory stores the vector EMF representations for Office and the English captions for the two PowerPoint schematics.

Figure_sources.csv gives the source stem, extension, PDF and EMF for each numbered item. Add the stated extension to the stem to locate an editable source. All artwork paths start at the parent directory of Data and Code. Program paths start at Data and Code. Publication_index.csv in Data and Code adds the quantitative inputs and the graphical abstract.

The 25 Matplotlib figures retain their plotted objects. The eight MATLAB figures store the plot arrays in UserData. The figures stage of run_study.m redraws these panels before export. For manual edits to the layout of a MATLAB figure, use export_matlab_figures with redraw set to false. The PowerPoint files contain editable text, grouped shapes and equations. Their slide notes identify the underlying evidence.


COLOUR AND SYMBOLS

The standard model key uses blue (#0072B2) for raw GPR, orange (#D55E00) for membrane GPR, slate (#64748B) for raw KRR and teal (#008C83) for membrane KRR. Circles, squares, triangles and diamonds distinguish these models where markers are used. When a panel encodes experimental programmes instead of models, the programme legend applies. The same programme retains its colour across panels with programme keys. In selection charts, dark green denotes a sufficient choice, pale green excess thickness, burnt orange an insufficient choice and light grey rejection. Panels comparing two outcomes or interventions carry their own legend. Colour scales show numerical values.

EXPORT

Each editable source has PDF, SVG and EMF companions. The standalone figures preserve the submitted layout. Use Code/export_editable_figures.py on the supplied Matplotlib objects for their PDF and SVG outputs. Code/pdf_to_emf.py converts those vector PDFs to EMF paths for Word. Use Python with PyMuPDF (tested with 2.2) for this optional conversion. Point --source at the PDF export directory and --output at a separate destination. Use PowerPoint for the schematics and graphical abstract, and Code/export_matlab_figures.m for MATLAB graphics. Graphical abstract values are stored in the chart workbooks.
