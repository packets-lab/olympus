"""Re-export an Astraea TensorFlow checkpoint without its global step collection."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="checkpoint prefix, without .meta")
    parser.add_argument("output", type=Path, help="new checkpoint prefix")
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error("choose a separate output prefix")
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tf.Graph().as_default():
        saver = tf.train.import_meta_graph(str(args.source) + ".meta")
        with tf.Session() as session:
            saver.restore(session, str(args.source))
            tf.get_default_graph().clear_collection("global_step")
            saver.save(session, str(args.output))


if __name__ == "__main__":
    main()
