"""Use the saved intermediate encoders to isolate the effect of the diatom stage."""
import plankton_queue as q

JOBS=['res-external-100','conv-external-100','dino-external-100']
if __name__=='__main__':
    q.JOBS=JOBS
    q.main()
