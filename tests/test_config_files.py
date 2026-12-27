"""Lettura comune dei file di configurazione (ticket #36, criterio 4). I file e i valori sono sintetici."""

import pytest
from config_helpers import at_row, write_csv

from forex_prediction.config_files import read_config_rows

NAME = "calendar_exceptions.csv"
HEADER = "start_utc,end_utc,kind,source"
COLUMNS = {"start_utc": str, "kind": {"documented": 1}.__getitem__, "source": str}


def test_rows_are_converted(tmp_path):
    path = write_csv(tmp_path, NAME, HEADER, "a,b,documented,s")
    assert read_config_rows(path, COLUMNS) == [{"start_utc": "a", "kind": 1, "source": "s"}]


def test_header_only_gives_no_rows(tmp_path):
    assert read_config_rows(write_csv(tmp_path, NAME, HEADER), COLUMNS) == []


def test_blank_lines_are_skipped(tmp_path):
    path = write_csv(tmp_path, NAME, HEADER, "", "a,b,documented,s", "")
    assert len(read_config_rows(path, COLUMNS)) == 1


def test_row_after_a_blank_line_reports_the_file_line(tmp_path):
    # il contatore delle righe di dati direbbe 2: la riga sbagliata è la quarta del file
    path = write_csv(tmp_path, NAME, HEADER, "", "", "a,b,holiday,s")
    with pytest.raises(ValueError, match=at_row(NAME, 4, ", colonna 'kind': valore non ammesso 'holiday'")):
        read_config_rows(path, COLUMNS)


def test_a_byte_order_mark_is_not_part_of_the_first_column(tmp_path):
    # Excel salva i CSV UTF-8 con un BOM: senza `utf-8-sig` la prima colonna si chiamerebbe '\ufeffstart_utc'
    path = tmp_path / NAME
    path.write_bytes(b"\xef\xbb\xbf" + (HEADER + "\na,b,documented,s\n").encode("utf-8"))
    assert read_config_rows(path, COLUMNS) == [{"start_utc": "a", "kind": 1, "source": "s"}]


def test_missing_column_in_header(tmp_path):
    path = write_csv(tmp_path, NAME, "start_utc,end_utc,source", "a,b,s")
    with pytest.raises(ValueError, match=at_row(NAME, 1, ": manca la colonna 'kind'")):
        read_config_rows(path, COLUMNS)


def test_empty_file_misses_the_first_column(tmp_path):
    with pytest.raises(ValueError, match=at_row(NAME, 1, ": manca la colonna 'start_utc'")):
        read_config_rows(write_csv(tmp_path, NAME), COLUMNS)


def test_short_row_names_its_line(tmp_path):
    # intestazione e cinque righe buone, poi la settima riga del file senza 'kind' e 'source'
    good = ["a,b,documented,s"] * 5
    path = write_csv(tmp_path, NAME, HEADER, *good, "a,b")
    with pytest.raises(ValueError, match=at_row(NAME, 7, ": manca la colonna 'kind'")):
        read_config_rows(path, COLUMNS)


def test_extra_field_is_reported(tmp_path):
    # una virgola non quotata nella source dà un campo in più: DictReader lo metterebbe sotto la chiave None
    path = write_csv(tmp_path, NAME, HEADER, "a,b,documented,fonte, con virgola")
    with pytest.raises(ValueError, match=at_row(NAME, 2, ": campi in più")):
        read_config_rows(path, COLUMNS)


def test_blank_mandatory_cell(tmp_path):
    path = write_csv(tmp_path, NAME, HEADER, "a,b, ,s")
    with pytest.raises(ValueError, match=at_row(NAME, 2, ": cella vuota nella colonna 'kind'")):
        read_config_rows(path, COLUMNS)


def test_optional_blank_cell_is_none_and_skips_the_converter(tmp_path):
    def never(text):
        raise AssertionError(f"il convertitore non va chiamato per {text!r}")

    path = write_csv(tmp_path, NAME, HEADER, "a, ,documented,s", "a,,documented,s")
    rows = read_config_rows(path, {"start_utc": str, "end_utc": never, "source": str}, optional=["end_utc"])
    assert rows == [{"start_utc": "a", "end_utc": None, "source": "s"}] * 2


def test_unknown_value(tmp_path):
    path = write_csv(tmp_path, NAME, HEADER, "a,b,holiday,s")
    with pytest.raises(ValueError, match=at_row(NAME, 2, ", colonna 'kind': valore non ammesso 'holiday'")):
        read_config_rows(path, COLUMNS)


def test_converter_value_error_keeps_its_text(tmp_path):
    path = write_csv(tmp_path, NAME, HEADER, "x,b,documented,s")
    with pytest.raises(ValueError, match=at_row(NAME, 2, ", colonna 'start_utc': invalid literal")):
        read_config_rows(path, {"start_utc": int, "kind": COLUMNS["kind"], "source": str})


def test_extra_header_columns_are_ignored(tmp_path):
    path = write_csv(tmp_path, NAME, HEADER, "a,b,documented,s")
    assert list(read_config_rows(path, COLUMNS)[0]) == ["start_utc", "kind", "source"]


def test_a_short_row_lacking_only_an_ignored_column_is_accepted(tmp_path):
    # `end_utc` non è fra le colonne lette: la sua assenza in fondo alla riga non è un errore
    path = write_csv(tmp_path, NAME, "start_utc,kind,source,end_utc", "a,documented,s")
    assert read_config_rows(path, COLUMNS) == [{"start_utc": "a", "kind": 1, "source": "s"}]
