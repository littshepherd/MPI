from mpi4py import MPI
import time

def calcular_pi():
    # Inicializar el entorno MPI
    comm = MPI.COMM_WORLD
    
    num_procs = comm.Get_size()
    
    rank = comm.Get_rank()

    total_terminos = 1_000_000_000
    terminos_por_nucleo = total_terminos // num_procs

    inicio = rank * terminos_por_nucleo
    # El último núcleo se queda con el residuo si la división no es exacta
    fin = total_terminos if rank == num_procs - 1 else inicio + terminos_por_nucleo

    # Sincronizamos el reloj en todos los núcleos antes de empezar
    comm.Barrier()
    inicio_tiempo = time.time()

    # --- CÁLCULO ---
    suma_parcial = 0.0
    for i in range(inicio, fin):
        termino = 1.0 / (2 * i + 1)
        if i % 2 == 0:
            suma_parcial += termino
        else:
            suma_parcial -= termino

    # --- COMUNICACIÓN MPI (Reducción) ---
    suma_global = comm.reduce(suma_parcial, op=MPI.SUM, root=0)

    # --- EL MAESTRO MUESTRA EL RESULTADO ---
    if rank == 0:
        pi_calculado = suma_global * 4
        fin_tiempo = time.time()
        
        print("========================================")
        print(f"Cálculo finalizado usando {num_procs} núcleos.")
        print(f"Tiempo de ejecución: {fin_tiempo - inicio_tiempo:.4f} segundos")
        print(f"Valor de PI (10 decimales): {pi_calculado:.10f}")
        print("========================================")

if __name__ == "__main__":
    calcular_pi()