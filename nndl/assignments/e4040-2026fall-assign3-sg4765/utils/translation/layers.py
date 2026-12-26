"""Task 3: a unidirectional LSTM encoder-decoder. Student implementation."""
import tensorflow as tf
from .config import PAD, SOS, EOS


class Encoder(tf.keras.layers.Layer):
    """
    The encoder section of our Seq2Seq model.

    It will consist of:
    1. An embedding layer to project the German input tokens to width
    2. An RNN layer to encode the sequence (in this case, we use the LSTM layer)
    """
    def __init__(self, vocab_size, width, num_layers=1, dropout=0.0):
        """
        Constructor for Encoder class.
        :param vocab_size: The size of the input vocabulary.
        :param width: The dimensionality of the embedding and each LSTM layer.
        :param num_layers: The number of stacked LSTM layers.
        :param dropout: The input dropout rate for each LSTM layer.
        """
        super().__init__()
        self.embedding = tf.keras.layers.Embedding(vocab_size, width, mask_zero=True)
        self.rnns = [tf.keras.layers.LSTM(width, return_sequences=(layer < num_layers - 1),
                                        return_state=True, dropout=dropout) for layer in range(num_layers)]

    def call(self, tokens, training=False):
        """
        Layer forward call() function.
        :param tokens: The input sequence of shape (batch_size, time_steps).
        :param training: Whether to enable training behavior, such as dropout.
        :return: One (hidden, cell) pair per LSTM layer. Each state has shape
        (batch_size, width). With one layer, return ((hidden, cell),).

        We discard the encoder outputs and use its final hidden and cell states
        to initialize the corresponding decoder layers.
        """
        sequence = self.embedding(tokens)
        states = []
        for rnn in self.rnns:
            sequence, hidden, cell = rnn(sequence, training=training)
            states.append((hidden, cell))
        return tuple(states)


class Decoder(tf.keras.layers.Layer):
    """
    The decoder section of our Seq2Seq model.

    It will consist of:
    1. An embedding layer to project the English target tokens to width
    2. An RNN layer to generate the English target sequence (in this case, we use the LSTM layer)
    3. A fully connected layer to project the output tokens from width to target vocab_size
    """
    def __init__(self, vocab_size, width, num_layers=1, dropout=0.0):
        """
        TODO:
        Constructor for Decoder class.
        :param vocab_size: The size of the target vocabulary.
        :param width: The dimensionality of the embedding and each LSTM layer.
        :param num_layers: The number of stacked LSTM layers.
        :param dropout: The input dropout rate for each LSTM layer.
        """
        super().__init__()
        # TODO 1a
        # Complete the constructor using an embedding, LSTM layer(s), and a vocabulary projection.
        # The LSTMs must return both sequences and states. Use the Encoder as a reference.
        # Required attribute names: In Decoder.__init__, name your embedding layer
        # self.embedding, your list of LSTM layers self.rnns, and your output Dense
        # layer self.projection. Use these same attributes in Decoder.call.
        # The supplied checks and checkpoint restoration code depend on these names.
        ########################################################################
        # YOUR CODE HERE
        ########################################################################

        self.embedding = tf.keras.layers.Embedding(vocab_size, width, mask_zero=True)
        self.rnns = [
            tf.keras.layers.LSTM(
                width,
                return_sequences=True,
                return_state=True,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ]
        self.projection = tf.keras.layers.Dense(vocab_size)

        ########################################################################
        # END YOUR CODE
        ########################################################################

    def call(self, tokens, states, training=False):
        """
        TODO:
        Layer forward call() function.
        :param tokens: The target sequence of shape (batch_size, time_steps).
                       With full teacher forcing, these are the correct previous tokens.
                       During generation, this is the current token, shaped (batch_size, 1).
        :param states: A tuple of (hidden, cell) pairs, one for each LSTM layer.
                       Each state has shape (batch_size, width).
        :param training: Whether to enable training behavior, such as dropout.
        :return: Logits of shape (batch_size, time_steps, vocab_size), and a tuple
                 of the updated (hidden, cell) pairs.

        Unlike the encoder, the decoder returns an output for every timestep.
        Use the corresponding input state pair to initialize each LSTM layer.
        """
        # TODO 1b
        # Embed the tokens, initialize each LSTM with its corresponding state pair,
        # and project the outputs to logits. Return the logits and all updated states.
        ########################################################################
        # YOUR CODE HERE
        ########################################################################

        sequence = self.embedding(tokens)
        updated_states = []
        for rnn, state in zip(self.rnns, states):
            sequence, hidden, cell = rnn(
                sequence,
                initial_state=state,
                training=training,
            )
            updated_states.append((hidden, cell))
        logits = self.projection(sequence)
        return logits, tuple(updated_states)

        ########################################################################
        # END YOUR CODE
        ########################################################################


class TranslationModel(tf.keras.Model):
    """
    The Translation Model consists of the encoder and decoder modules.
    During training, the supplied trainer chooses between correct previous tokens and model predictions. During inference, the decoder always uses its own predictions.
    """
    def __init__(self, source_vocab_size, target_vocab_size, width=256,
                 num_layers=1, dropout=0.0, max_decode_steps=39):
        """
        Constructor for TranslationModel class.
        :param source_vocab_size: The size of the German vocabulary.
        :param target_vocab_size: The size of the English vocabulary.
        :param width: The embedding and LSTM width.
        :param num_layers: The number of encoder and decoder LSTM layers.
        :param dropout: The input dropout rate for each LSTM layer.
        :param max_decode_steps: The maximum number of generated tokens, including EOS.
        """
        super().__init__()
        self.encoder = Encoder(source_vocab_size, width, num_layers, dropout)
        self.decoder = Decoder(target_vocab_size, width, num_layers, dropout)
        self.max_decode_steps = max_decode_steps

    def call(self, inputs, training=False):
        """
        TODO:
        Model forward call() function for teacher forcing.
        :param inputs: (source_tokens, decoder_inputs), with shapes
        (batch_size, source_length) and (batch_size, target_length - 1).
        :param training: Whether to enable training behavior, such as dropout.
        :return: Logits of shape (batch_size, target_length - 1, target_vocab_size).

        Encode the German sentence, then pass both the hidden and cell states
        to the decoder together with the decoder input tokens.
        """
        source_tokens, decoder_inputs = inputs
        # TODO 2
        # Feed the German sentence to the encoder, then pass the decoder input tokens
        # and the encoder hidden/cell states to the decoder. Return the logits.
        ########################################################################
        # YOUR CODE HERE
        ########################################################################

        states = self.encoder(source_tokens, training=training)
        logits, _ = self.decoder(decoder_inputs, states, training=training)
        return logits

        ########################################################################
        # END YOUR CODE
        ########################################################################

    def decode_step(self, token, states):
        """
        TODO:
        Predict one token during generation.
        :param token: The current token, shaped (batch_size, 1).
        :param states: One (hidden, cell) pair per decoder LSTM layer.
        :return: Predicted token IDs of shape (batch_size,), with dtype int32,
        and the updated state pairs to use for the next step.
        """
        # TODO 4
        # Run the decoder for the current token. Use argmax at the final timestep
        # and return the int32 token IDs together with the updated states.
        ########################################################################
        # YOUR CODE HERE
        ########################################################################

        logits, states = self.decoder(token, states, training=False)
        prediction = tf.argmax(logits[:, -1, :], axis=-1, output_type=tf.int32)
        return prediction, states

        ########################################################################
        # END YOUR CODE
        ########################################################################

    @tf.function(reduce_retracing=True)
    def generate(self, source_tokens):
        """Provided loop: predictions only, with EOS termination and PAD handling."""
        states = self.encoder(source_tokens, training=False)
        batch_size = tf.shape(source_tokens)[0]
        token = tf.fill((batch_size, 1), SOS)
        finished = tf.zeros((batch_size,), dtype=tf.bool)
        output = tf.TensorArray(tf.int32, size=self.max_decode_steps)
        for time_step in tf.range(self.max_decode_steps):
            prediction, states = self.decode_step(token, states)
            prediction = tf.where(finished, PAD, prediction)
            output = output.write(time_step, prediction)
            finished = finished | (prediction == EOS)
            token = prediction[:, None]
        return tf.transpose(output.stack())
