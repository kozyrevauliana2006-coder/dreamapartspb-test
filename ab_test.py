from math import ceil, sqrt
from scipy.stats import norm, fisher_exact, chi2_contingency

def sample_size(p1, mde, alpha=0.05, power=0.8):
    # p1 — базовая конверсия, mde — относительный эффект
    p2 = p1 * (1 + mde)
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    n = z**2 * (p1*(1-p1) + p2*(1-p2)) / (p2-p1)**2
    return ceil(n)

print("Необходимая выборка:", sample_size(0.1186, 0.60))


def ab_test(x_a, n_a, x_b, n_b, alpha=0.05):
    p_a, p_b = x_a / n_a, x_b / n_b

    # Z-тест для сравнения двух долей
    p = (x_a + x_b) / (n_a + n_b)
    se = sqrt(p*(1-p) * (1/n_a + 1/n_b))
    z = (p_b - p_a) / se
    p_value = 2 * (1 - norm.cdf(abs(z)))

    # 95% доверительный интервал разницы конверсий
    se_d = sqrt(p_a*(1-p_a)/n_a + p_b*(1-p_b)/n_b)
    k = norm.ppf(1 - alpha / 2)
    d = p_b - p_a

    return z, p_value, (d - k*se_d, d + k*se_d)


result = ab_test(11, 68, 4, 50)

print("Z-статистика:", round(result[0], 2))
print("P-value Z-теста:", round(result[1], 4))
print("95% доверительный интервал:",
      (float(round(result[2][0] * 100, 2)),
       float(round(result[2][1] * 100, 2))), "п. п.")

# Таблица 2×2 для теста Фишера и критерия хи-квадрат
# Строки — варианты, столбцы — [событие, нет события]
table = [[11, 57],  # A: 11 из 68
         [4, 46]]   # B: 4 из 50

odds, p_f = fisher_exact(table)
print("P-value теста Фишера:", round(p_f, 3))

chi2, p_c, *_ = chi2_contingency(table, correction=False)
print("Хи-квадрат:", round(chi2, 2))
print("P-value критерия хи-квадрат:", round(p_c, 3))
