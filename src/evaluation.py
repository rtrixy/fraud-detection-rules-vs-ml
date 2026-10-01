import numpy as np


def evaluer(y, alerte, montant, nb_jours):
    """Indicateurs métier d'un système d'alertes."""
    y = np.asarray(y).astype(bool)
    alerte = np.asarray(alerte).astype(bool)
    montant = np.asarray(montant)

    vraies_alertes = (y & alerte).sum()
    nb_alertes = alerte.sum()

    return {
        "taux_alerte": alerte.mean(),
        "alertes_par_jour": nb_alertes / nb_jours,
        "precision": vraies_alertes / nb_alertes if nb_alertes else 0.0,
        "rappel_nb": vraies_alertes / y.sum(),
        "rappel_montant": montant[y & alerte].sum() / montant[y].sum(),
        "fausses_alertes": int((alerte & ~y).sum()),
    }