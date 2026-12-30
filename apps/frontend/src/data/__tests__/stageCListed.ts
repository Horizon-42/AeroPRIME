/**
 * The listed set the Python code WRITES (post-training D176, frontend F5: stage C's export with `--windows`, a window list
 * of the synthetic flight's selection window — `learning/ts_transformer/tests/test_window_training_export.py` writes
 * `fixtures/stage_c_listed/`; never edited by hand): its cohort is the list's.
 */
import indexFile from "./fixtures/stage_c_listed/index_post_v5.json";
import sampleFile from "./fixtures/stage_c_listed/listed/sample.json";
import procedureFile from "./fixtures/stage_c_listed/procedure_v1.json";

/** The airport's procedure file beside the sets (`training_procedure.PROCEDURE_FILE`, written by the same export). */
export const stageCListedProcedureFile = (): Record<string, any> => structuredClone(procedureFile) as Record<string, any>;
export const stageCListedIndex = (): Record<string, any> => structuredClone(indexFile) as Record<string, any>;
export const stageCListedSampleFile = (): Record<string, any> => structuredClone(sampleFile) as Record<string, any>;
