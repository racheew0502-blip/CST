"""pyLesionLoad 上游的两个核心函数。后端读图改为传入已校验的 NumPy 数组。
Copyright (c) 2025 Brady Williamson PhD. MIT 许可见 docs/pyLesionLoad-LICENSE.txt。
https://github.com/willi3by/pyLesionLoad/blob/a4563f88bf310f4b2fb139d507061030de2328c5/lesion_load_ops/lesion_load_calc.py
保留积分、峰值和严格大于 5% 的判定。两个输入共用相同顺序的采样点。
"""
import numpy as np


def extract_lesion_load_cramer(subsections, lesion):
    all_subsection_perc = []
    for subsection in subsections:
        overlap = lesion * subsection
        perc_damage = (overlap.sum() / subsection.sum()) * 100
        all_subsection_perc.append(perc_damage)
    subsections_injured = np.array(all_subsection_perc) > 5
    total_subsections_injured = np.sum(subsections_injured)
    perc_subsections_injured = (total_subsections_injured/16)*100
    return perc_subsections_injured, subsections_injured

def calculate_prob_weighted_lesion_load(tract_data, lesion_data, return_max=False):
    overlap = tract_data * lesion_data
    slice_weights = [np.count_nonzero(tract_data[...,i]) for i in range(tract_data.shape[-1])]
    max_area = np.max(slice_weights)
    lesion_load = []
    for i in range(overlap.shape[-1]):
        s = np.sum(overlap[...,i])
        if slice_weights[i] == 0:
            weighted_s = 0
        else:
            weighted_s = s * (max_area / slice_weights[i])
        lesion_load.append(weighted_s)
    if return_max:
        return np.max(lesion_load), lesion_load
    else:
        integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        lesion_load_auc = integrate(lesion_load)
        return lesion_load_auc, lesion_load
