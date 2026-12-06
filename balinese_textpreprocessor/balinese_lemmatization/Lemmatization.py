from .LemmatizationRules import LemmatizationRules
import re


class Lemmatization:
    """Rule-based Balinese lemmatizer with a Levenshtein-distance fallback.

    Args:
        vocabs (list): Balinese root-word vocabulary (order matters: on equal distance the earlier word wins).
        max_distance (int or None): largest Levenshtein distance accepted by the fallback (default 2).
            A word whose nearest vocabulary word is farther away is returned unchanged (lower-cased).
            None restores the legacy behaviour (any vocabulary word closer than len(word)).
    """

    DEFAULT_MAX_DISTANCE = 2

    def __init__(self, vocabs, max_distance=DEFAULT_MAX_DISTANCE):
        self.LemmatizationRules = LemmatizationRules(vocabs)
        self.rules = self.LemmatizationRules.regex_rules()
        self.max_distance = max_distance

    def stemming(self, input_word):
        # cek dulu di db
        listStem = []
        listStem.append(input_word)
        if (self.LemmatizationRules.checkVocab(input_word)):
            returnWord = input_word
            matchRule = False
            message = False
            listStem = False
        else:
            for z in self.rules:
                for i in z:
                    returnWord = False
                    matchRule = False
                    message = False
                    wrap = False
                    if (self.LemmatizationRules.checkRegex(i['rule'], input_word)):
                        matchRule = i['rule']
                        tempWord = input_word
                        # print(matchRule)
                        if (i['type'] == 'wrap'):
                            wrap = True

                        for j in i['action']:
                            if (isinstance(j['to'], list)):
                                for x in j['to']:
                                    tempWord2 = (
                                        re.sub(j['from'], x, tempWord))
                                    listStem.append(tempWord2)
                                    # print(tempWord2)
                                    # Jika wrap lakukan ini
                                    if (wrap):
                                        tempWord = tempWord2

                                    if (self.LemmatizationRules.checkVocab(tempWord2)):
                                        returnWord = tempWord2
                                        message = False
                                        break
                                    else:
                                        message = 'not found on vocab'
                            else:
                                tempWord2 = re.sub(
                                    j['from'], j['to'], tempWord)
                                listStem.append(tempWord2)
                                # print(tempWord2)
                                tempWord = tempWord2
                                if (self.LemmatizationRules.checkVocab(tempWord2)):
                                    returnWord = tempWord2
                    if returnWord is not False:
                        break
                if returnWord is not False:
                    break
        r = {'word': input_word, 'matchRule': matchRule, 'stemWord': returnWord,
             'message': message, 'listStem': listStem}
        return r

    def lavenshteinDistance(self, recommendationWord, word):
        s1 = recommendationWord
        s2 = word

        if len(s1) > len(s2):
            s1, s2 = s2, s1
        distances = range(len(s1) + 1)
        for i2, c2 in enumerate(s2):
            distances_ = [i2+1]
            for i1, c1 in enumerate(s1):
                if c1 == c2:
                    distances_.append(distances[i1])
                else:
                    distances_.append(
                        1 + min((distances[i1], distances[i1 + 1], distances_[-1])))
            distances = distances_
        return distances[-1]

    _UNSET = object()

    def lemmatization(self, input_word, is_proper_noun=False, max_distance=_UNSET):
        """Lemma of one word.

        Args:
            input_word (str): the word (any case; it is lower-cased first).
            is_proper_noun (bool): True for a proper name (person, place, ...): returned lower-cased, unchanged.
                Use TextPreprocessor.detect_proper_nouns to find them from the original (cased) text.
            max_distance (int or None): overrides the instance's Levenshtein limit for this call.

        Order: proper-noun guard -> vocabulary/affix rules -> hyphenated words (a full reduplication
        such as "anak-anak" takes the lemma of its base, other hyphenated words are kept) ->
        nearest vocabulary word within max_distance -> the word itself.
        """
        if max_distance is Lemmatization._UNSET:
            max_distance = self.max_distance
        word = input_word.lower()
        if is_proper_noun:
            return word
        hasil = self.stemming(word)
        output = hasil['stemWord']
        if output is not False:
            return output

        if max_distance is not None and '-' in word.strip('-'):
            parts = word.strip('-').split('-')
            if len(set(parts)) == 1:
                return self.lemmatization(parts[0], max_distance=max_distance)
            return word

        # nearest vocabulary word; legacy limit: distance < len(word)
        longest = len(input_word)
        if max_distance is not None:
            longest = min(longest, max_distance + 1)
        recommend = word if max_distance is not None else input_word
        for recWord in hasil['listStem']:
            for vocab_word in self.LemmatizationRules.vocabs:
                # |len difference| is a lower bound of the distance: skip words that cannot be closer
                if abs(len(vocab_word) - len(recWord)) >= longest:
                    continue
                distance = self.lavenshteinDistance(recWord, vocab_word)
                if distance < longest:
                    longest = distance
                    recommend = vocab_word
        return recommend

    def lemmatizationNoLavenshteinDistance(self, input_word):
        hasil = self.stemming(input_word.lower())
        output = hasil['stemWord']
        if (output == False):
            longest = len(input_word)
            output = input_word
        return output

    def lemmatizationDetail(self, input_word):
        hasil = self.stemming(input_word.lower())
        output = hasil['stemWord']

        if (output == False):
            longest = len(input_word)
            recommend = input_word

            for recWord in hasil['listStem']:
                for word in self.LemmatizationRules.vocabs:
                    distance = self.lavenshteinDistance(recWord, word)
                    if (distance < longest):
                        longest = distance
                        recommend = word
            output = recommend
