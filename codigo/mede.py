"""Roda um comando e registra tempo de parede, tempo de CPU e memória máxima (para a tabela de requisitos práticos).
Uso: python codigo/mede.py ROTULO comando [argumentos...]
Acrescenta uma linha a resultados/analise/r3_tempos.csv (ou ao arquivo em FM_TEMPOS)."""
import csv, os, resource, subprocess, sys, time

rotulo, cmd = sys.argv[1], sys.argv[2:]
t0 = time.time()
r = subprocess.run(cmd)
dt = time.time() - t0
u = resource.getrusage(resource.RUSAGE_CHILDREN)   # só os processos deste comando
arq = os.environ.get("FM_TEMPOS", "resultados/analise/r3_tempos.csv")
novo = not os.path.exists(arq)
with open(arq, "a", newline="") as f:
    w = csv.writer(f)
    if novo:
        w.writerow(["rotulo", "segundos", "cpu_segundos", "memoria_max_mb", "codigo_saida", "quando"])
    w.writerow([rotulo, round(dt, 1), round(u.ru_utime + u.ru_stime, 1), round(u.ru_maxrss / 1024, 1), r.returncode,
                time.strftime("%Y-%m-%d %H:%M")])
print(f"[mede] {rotulo}: {dt:.0f}s de parede, {u.ru_utime + u.ru_stime:.0f}s de CPU, {u.ru_maxrss / 1024:.0f} MB", flush=True)
sys.exit(r.returncode)
