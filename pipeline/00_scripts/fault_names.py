"""English names of the seven ground-truth fault categories."""

# Keys are Classify_PostMortemFile's Defaut values, in the column order
# of fault_column_names (FAULT_CATEGORIES in prepare_data_cluster_v8.py).
FAULT_NAMES_EN = {
    'Seuil pick-up': 'Pickup threshold',
    'Coupure externe rapide': 'Fast external cutoff',
    'Absence autorisation RF': 'RF authorization absent',
    'Seuil de vide': 'Vacuum threshold',
    'Claquage ou quench cavité': 'Cavity quench/breakdown',
    'Dép seuil de sécurité RF': 'RF safety threshold exceeded',
    'Rég signal RF hors tolérance': 'RF regulation out of tolerance',
}
FAULT_LABELS = list(FAULT_NAMES_EN.values())


def slug(name):
    """Metric-name slug of a category, French or English name."""
    english = FAULT_NAMES_EN.get(name, name)
    return ''.join(c if c.isalnum() else '_' for c in english.lower()).strip('_')
